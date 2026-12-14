"""Socle commun des chats, indépendant des plateformes.

- ChatMessage : un message, quelle que soit la plateforme, avec des rôles normalisés ;
- états de connexion (pastilles de l'interface) et Backoff (attente avant de se reconnecter) ;
- ChatClientBase : un fil par chat, qui se reconnecte tout seul. Twitch, Kick, YouTube et
  TikTok n'en écrivent que la connexion (_connect_and_listen) et la lecture de leurs messages.

Lecture seule et anonyme partout : aucun compte, aucun jeton, aucun message n'est jamais écrit
dans le chat. Les rôles ne viennent que de ce que la plateforme affiche publiquement ; un client ne
peut pas en ajouter (voir ChatMessage.roles).
"""

from __future__ import annotations

import json
import logging
import ssl
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from .i18n import tr

log = logging.getLogger(__name__)

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Rôles normalisés, du plus large au plus restreint (les permissions de commands.py s'y réfèrent).
BROADCASTER, MODERATOR, VIP, SUBSCRIBER = "broadcaster", "moderator", "vip", "subscriber"
ROLES = frozenset({BROADCASTER, MODERATOR, VIP, SUBSCRIBER})


def twitch_roles(tags: dict, user: str, channel: str | None) -> frozenset[str]:
    """Rôles d'un message Twitch, d'après ses tags IRC publics (badges, mod, subscriber, vip).
    Le propriétaire de la chaîne est aussi reconnu à son pseudo (channel=None : pas cette règle)."""
    badges = {b.split("/")[0] for b in tags.get("badges", "").split(",") if b}
    roles = set()
    if BROADCASTER in badges or (channel is not None and user == channel):
        roles.add(BROADCASTER)
    if tags.get("mod") == "1" or MODERATOR in badges:
        roles.add(MODERATOR)
    if VIP in badges or VIP in tags:
        roles.add(VIP)
    if tags.get("subscriber") == "1" or badges & {"subscriber", "founder"}:
        roles.add(SUBSCRIBER)
    return frozenset(roles)


@dataclass
class ChatMessage:
    user: str                     # identifiant (minuscules)
    display_name: str
    text: str
    channel: str
    tags: dict = field(default_factory=dict)  # données brutes de la plateforme (emotes Twitch...)
    platform: str = "twitch"      # twitch | kick | youtube | tiktok
    # Rôles normalisés, donnés par le client de la plateforme. None (message construit à la main,
    # anciennes extensions) : déduits des tags comme un message Twitch.
    roles: frozenset[str] | None = None

    def __post_init__(self):
        if self.roles is None:
            # Pseudo = chaîne : propriétaire sur Twitch seulement (ailleurs, n'importe qui peut
            # prendre le pseudo d'une chaîne).
            self.roles = twitch_roles(self.tags, self.user, self.channel if self.platform == "twitch" else None)
        else:
            self.roles = frozenset(self.roles) & ROLES  # jamais de rôle inventé

    @property
    def badges(self) -> set[str]:
        """Badges bruts façon Twitch (compatibilité : préférer roles)."""
        raw = self.tags.get("badges", "")
        return {b.split("/")[0] for b in raw.split(",") if b}

    @property
    def is_broadcaster(self) -> bool:
        return BROADCASTER in self.roles

    @property
    def is_moderator(self) -> bool:
        return self.is_broadcaster or MODERATOR in self.roles

    @property
    def is_vip(self) -> bool:
        return VIP in self.roles

    @property
    def is_subscriber(self) -> bool:
        return SUBSCRIBER in self.roles


# État de la connexion d'un client de chat (lu par l'interface pour la pastille de couleur)
DISCONNECTED = "disconnected"   # arrêté
CONNECTING = "connecting"       # connexion en cours
CONNECTED = "connected"         # le chat est lu
WAITING = "waiting"             # pas en live / coupé : nouvel essai automatique bientôt


class Backoff:
    """Attente avant de se reconnecter : 1 s, puis le double à chaque échec, jusqu'à 60 s. Une
    connexion qui a tenu STABLE secondes remet le compteur à zéro : après des heures de live, une
    coupure ne fait plus attendre une minute à cause des coupures précédentes."""

    STABLE, MAX = 60, 60.0

    def __init__(self):
        self.delay = 1.0
        self._since: float | None = None  # connecté depuis

    def connected(self) -> None:
        if self._since is None:
            self._since = time.monotonic()

    def next(self) -> float:
        """Connexion perdue ou refusée : durée de l'attente."""
        if self._since is not None and time.monotonic() - self._since >= self.STABLE:
            self.delay = 1.0
        self._since = None
        delay, self.delay = self.delay, min(self.delay * 2, self.MAX)
        return delay


class OfflineError(Exception):
    """La chaîne n'est pas en live : on réessaie plus tard, sans bruit."""


def ssl_context() -> ssl.SSLContext:
    try:  # certificats de certifi : fiables avec un Python portable
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def http_get(url: str, headers: dict | None = None, data: bytes | None = None,
             timeout: float = 15) -> str:
    req = urllib.request.Request(url, data=data, headers={"User-Agent": BROWSER_UA, **(headers or {})})
    ctx = ssl_context() if url.startswith("https") else None
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_json(url: str, body: dict | None = None, headers: dict | None = None,
              timeout: float = 15) -> dict:
    data = None
    hdrs = {"Accept": "application/json", **(headers or {})}
    if body is not None:
        data = json.dumps(body).encode()
        hdrs["Content-Type"] = "application/json"
    return json.loads(http_get(url, hdrs, data, timeout))


def make_message(platform: str, user: str, display_name: str, text: str, channel: str,
                 roles: set[str]) -> ChatMessage:
    """roles : sous-ensemble de ROLES. Les badges façon Twitch restent écrits dans les tags,
    pour les extensions qui les lisaient."""
    roles = frozenset(roles) & ROLES
    badges = ",".join(f"{r}/1" for r in sorted(roles))
    return ChatMessage(user.lower(), display_name or user, text, channel, {"badges": badges}, platform, roles)


STOP_SECONDS = 3  # attente au plus de la fin du fil d'un chat


def stop_all(clients) -> None:
    """Arrête plusieurs chats ensemble : tous sont prévenus, puis attendus jusqu'à une même
    échéance. La fermeture de l'appli ne dure pas STOP_SECONDS par chat bloqué."""
    clients = list(clients)
    for client in clients:
        request = getattr(client, "request_stop", None)
        if request:
            request()
    deadline = time.monotonic() + STOP_SECONDS
    for client in clients:
        if isinstance(client, ChatClientBase):
            client.stop(timeout=max(0.0, deadline - time.monotonic()))
        else:
            client.stop()


class ChatClientBase:
    platform = "?"
    label = "?"
    offline_retry_s = 30.0

    def __init__(self, channel: str, on_message: Callable[[ChatMessage], None],
                 on_status: Callable[[str], None] | None = None):
        self.channel = self.normalize(channel)
        self.on_message = on_message
        self.on_status = on_status or (lambda s: None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._backoff = Backoff()
        self.state = DISCONNECTED

    def _status(self, text: str, state: str) -> None:
        """Change l'état (pastille de l'interface) puis prévient avec le texte."""
        self.state = state
        if state == CONNECTED:
            self._backoff.connected()
        self.on_status(text)

    @staticmethod
    def normalize(channel: str) -> str:
        return channel.strip().lstrip("@#").lower()

    def start(self) -> None:
        if not self.channel:
            raise ValueError(tr("Indique le nom de ta chaîne {platform}.", platform=self.label))
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"{self.platform}-chat", daemon=True)
        self._thread.start()

    def request_stop(self) -> None:
        """Demande l'arrêt sans l'attendre (débloque une attente réseau en cours)."""
        self._stop.set()
        try:
            self._interrupt()
        except Exception:
            log.debug("interruption du chat %s", self.label, exc_info=True)

    def stop(self, timeout: float | None = None) -> None:
        self.request_stop()
        if self._thread:
            self._thread.join(timeout=STOP_SECONDS if timeout is None else timeout)
        self._status(tr("Déconnecté"), DISCONNECTED)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def emit(self, msg: ChatMessage) -> None:
        if not msg.text.strip():
            return
        try:
            self.on_message(msg)
        except Exception:  # ne jamais tuer la connexion à cause d'un message
            log.exception("Erreur pendant le traitement d'un message")

    def _run(self) -> None:
        while not self._stop.is_set():
            wait = None
            try:
                self._status(self._connecting_text(), CONNECTING)
                self._connect_and_listen()
            except OfflineError as exc:
                wait = self.offline_retry_s
                self._status(tr("{reason} : nouvel essai dans {seconds} s",
                                reason=str(exc) or tr("Pas en live"), seconds=f"{wait:.0f}"), WAITING)
            except Exception as exc:  # réseau, format inattendu, blocage...
                if self._stop.is_set():
                    break
                log.warning("Chat %s : %s", self.label, exc)
            if self._stop.is_set():
                break
            if wait is None:
                wait = self._backoff.next()
                self._status(tr("Reconnexion dans {seconds} s...", seconds=f"{wait:.0f}"), WAITING)
            self._stop.wait(wait)

    def _connecting_text(self) -> str:
        return tr("Connexion...")

    # à implémenter -----------------------------------------------------------
    def _connect_and_listen(self) -> None:
        raise NotImplementedError

    def _interrupt(self) -> None:
        """Débloque une attente réseau en cours (appelé depuis stop())."""
