"""Client du chat Twitch en lecture seule (IRC anonyme, aucun identifiant requis)."""

from __future__ import annotations

import logging
import random
import socket
from typing import Callable

# ChatMessage, états et Backoff sont communs à toutes les plateformes : importés d'ici pour
# les extensions écrites avant leur déplacement dans chat_base.
from .chat_base import (  # noqa: F401
    CONNECTED, CONNECTING, DISCONNECTED, WAITING, Backoff, ChatClientBase, ChatMessage, ssl_context,
)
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


class TwitchChatClient(ChatClientBase):
    """Thread qui reste connecté au chat et appelle on_message pour chaque message."""

    platform = "twitch"
    label = "Twitch"

    def __init__(
        self,
        channel: str,
        on_message: Callable[[ChatMessage], None],
        on_status: Callable[[str], None] | None = None,
        host: str = HOST,
        port: int = PORT,
        use_tls: bool = True,
    ):
        super().__init__(channel, on_message, on_status)
        self.host, self.port, self.use_tls = host, port, use_tls
        self._sock: socket.socket | None = None

    def _connecting_text(self) -> str:
        return tr("Connexion à {channel}...", channel=f"#{self.channel}")

    def _interrupt(self) -> None:
        sock = self._sock
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def _send(self, text: str) -> None:
        assert self._sock
        self._sock.sendall((text + "\r\n").encode("utf-8"))

    def _connect_and_listen(self) -> None:
        raw = socket.create_connection((self.host, self.port), timeout=10)
        self._sock = ssl_context().wrap_socket(raw, server_hostname=self.host) if self.use_tls else raw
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
                self.emit(msg)
