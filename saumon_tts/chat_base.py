"""Socle commun des clients de chat Kick, YouTube et TikTok.

Chaque client tourne dans son propre thread, se reconnecte tout seul et
transforme les messages de sa plateforme en ChatMessage (même format que
Twitch). Les rôles sont traduits en "badges" façon Twitch (broadcaster,
moderator, vip, subscriber) pour que les permissions et !ttsskip marchent
partout de la même manière.
"""

from __future__ import annotations

import json
import logging
import ssl
import threading
import urllib.request
from typing import Callable

from .i18n import tr
from .twitch_chat import CONNECTED, CONNECTING, DISCONNECTED, WAITING, Backoff, ChatMessage  # noqa: F401

log = logging.getLogger(__name__)

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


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
    """roles : sous-ensemble de {broadcaster, moderator, vip, subscriber}."""
    badges = ",".join(f"{r}/1" for r in sorted(roles))
    return ChatMessage(user.lower(), display_name or user, text, channel, {"badges": badges}, platform)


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

    def stop(self) -> None:
        self._stop.set()
        try:
            self._interrupt()
        except Exception:
            log.debug("interruption du chat %s", self.label, exc_info=True)
        if self._thread:
            self._thread.join(timeout=3)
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
                self._status(tr("Connexion..."), CONNECTING)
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

    # à implémenter -----------------------------------------------------------
    def _connect_and_listen(self) -> None:
        raise NotImplementedError

    def _interrupt(self) -> None:
        """Débloque une attente réseau en cours (appelé depuis stop())."""
