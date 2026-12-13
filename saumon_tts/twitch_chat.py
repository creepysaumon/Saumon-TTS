"""Client du chat Twitch en lecture seule (IRC anonyme, aucun identifiant requis)."""

from __future__ import annotations

import logging
import random
import socket
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .i18n import tr

log = logging.getLogger(__name__)

HOST = "irc.chat.twitch.tv"
PORT = 6697
QUIET_SECONDS = 60   # rien reçu depuis : on demande à Twitch s'il est toujours là
ANSWER_SECONDS = 15  # sans réponse au bout de ce délai : connexion morte

_TAG_ESCAPES = {"\\:": ";", "\\s": " ", "\\\\": "\\", "\\r": "\r", "\\n": "\n"}


def _unescape(value: str) -> str:
    out, i = [], 0
    while i < len(value):
        pair = value[i : i + 2]
        if pair in _TAG_ESCAPES:
            out.append(_TAG_ESCAPES[pair])
            i += 2
        else:
            out.append(value[i])
            i += 1
    return "".join(out)


@dataclass
class ChatMessage:
    user: str                     # login (minuscules)
    display_name: str
    text: str
    channel: str
    tags: dict = field(default_factory=dict)
    platform: str = "twitch"      # twitch | kick | youtube | tiktok

    @property
    def badges(self) -> set[str]:
        raw = self.tags.get("badges", "")
        return {b.split("/")[0] for b in raw.split(",") if b}

    @property
    def is_broadcaster(self) -> bool:
        return "broadcaster" in self.badges or (self.platform == "twitch" and self.user == self.channel)

    @property
    def is_moderator(self) -> bool:
        return self.is_broadcaster or self.tags.get("mod") == "1" or "moderator" in self.badges

    @property
    def is_vip(self) -> bool:
        return "vip" in self.badges or "vip" in self.tags

    @property
    def is_subscriber(self) -> bool:
        return self.tags.get("subscriber") == "1" or bool(
            self.badges & {"subscriber", "founder"}
        )


def parse_privmsg(line: str) -> ChatMessage | None:
    tags: dict[str, str] = {}
    if line.startswith("@"):
        raw_tags, _, line = line[1:].partition(" ")
        for item in raw_tags.split(";"):
            k, _, v = item.partition("=")
            tags[k] = _unescape(v)
    if not line.startswith(":"):
        return None
    prefix, _, rest = line[1:].partition(" ")
    command, _, rest = rest.partition(" ")
    if command != "PRIVMSG":
        return None
    channel, _, text = rest.partition(" :")
    user = prefix.split("!", 1)[0].lower()
    # /me : "\x01ACTION texte\x01"
    if text.startswith("\x01ACTION ") and text.endswith("\x01"):
        text = text[8:-1]
    return ChatMessage(
        user=user,
        display_name=tags.get("display-name") or user,
        text=text,
        channel=channel.lstrip("#").lower(),
        tags=tags,
    )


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


class TwitchChatClient:
    """Thread qui reste connecté au chat et appelle on_message pour chaque message."""

    platform = "twitch"

    def __init__(
        self,
        channel: str,
        on_message: Callable[[ChatMessage], None],
        on_status: Callable[[str], None] | None = None,
        host: str = HOST,
        port: int = PORT,
        use_tls: bool = True,
    ):
        self.host, self.port, self.use_tls = host, port, use_tls
        self.channel = channel.strip().lstrip("#").lower()
        self.on_message = on_message
        self.on_status = on_status or (lambda s: None)
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._backoff = Backoff()
        self.state = DISCONNECTED

    def _status(self, text: str, state: str) -> None:
        self.state = state
        if state == CONNECTED:
            self._backoff.connected()
        self.on_status(text)

    def start(self) -> None:
        if not self.channel:
            raise ValueError(tr("Indique le nom de ta chaîne Twitch."))
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="twitch-chat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        sock = self._sock
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        if self._thread:
            self._thread.join(timeout=3)
        self._status(tr("Déconnecté"), DISCONNECTED)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _send(self, text: str) -> None:
        assert self._sock
        self._sock.sendall((text + "\r\n").encode("utf-8"))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._status(tr("Connexion à {channel}...", channel=f"#{self.channel}"), CONNECTING)
                self._connect_and_listen()
            except (OSError, ValueError) as exc:
                if self._stop.is_set():
                    break
                log.warning("Chat Twitch : %s", exc)
            if self._stop.is_set():
                break
            wait = self._backoff.next()
            self._status(tr("Reconnexion dans {seconds} s...", seconds=f"{wait:.0f}"), WAITING)
            self._stop.wait(wait)

    def _connect_and_listen(self) -> None:
        raw = socket.create_connection((self.host, self.port), timeout=10)
        if self.use_tls:
            try:  # certificats de certifi : fiables avec un Python portable (macOS/Linux)
                import certifi

                ctx = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ctx = ssl.create_default_context()
            self._sock = ctx.wrap_socket(raw, server_hostname=self.host)
        else:
            self._sock = raw
        try:
            self._listen()
        finally:
            self._sock.close()

    def _listen(self) -> None:
        self._sock.settimeout(QUIET_SECONDS)
        nick = f"justinfan{random.randint(10000, 99999)}"
        self._send("CAP REQ :twitch.tv/tags twitch.tv/commands")
        self._send("PASS SCHMOOPIIE")
        self._send(f"NICK {nick}")
        self._send(f"JOIN #{self.channel}")

        buffer, asked = "", False
        while not self._stop.is_set():
            try:
                data = self._sock.recv(4096)
            except TimeoutError:  # chat calme, ou connexion morte (Wi-Fi coupé, PC sorti de veille...)
                if asked:
                    raise ConnectionError("Twitch ne répond plus") from None
                asked = True
                self._send("PING :saumon-tts")
                self._sock.settimeout(ANSWER_SECONDS)
                continue
            if not data:
                raise ConnectionError("connexion fermée par Twitch")
            if asked:
                asked = False
                self._sock.settimeout(QUIET_SECONDS)
            buffer += data.decode("utf-8", errors="replace")
            *lines, buffer = buffer.split("\r\n")
            for line in lines:
                self._handle(line)

    def _handle(self, line: str) -> None:
        if not line:
            return
        if line.startswith("PING"):
            self._send("PONG" + line[4:])
            return
        parts = line.split(" ")
        cmd_index = 2 if line.startswith("@") else 1
        command = parts[cmd_index] if len(parts) > cmd_index else ""
        if command == "JOIN":
            self._status(tr("Connecté à {channel}", channel=f"#{self.channel}"), CONNECTED)
        elif command == "RECONNECT":
            raise ConnectionError("Twitch demande une reconnexion")
        elif command == "NOTICE" and "Login" in line:
            raise ConnectionError(line)
        elif command == "PRIVMSG":
            msg = parse_privmsg(line)
            if msg:
                try:
                    self.on_message(msg)
                except Exception:  # ne jamais tuer la connexion à cause d'un message
                    log.exception("Erreur pendant le traitement d'un message")
