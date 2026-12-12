"""Chat Kick en lecture seule, sans compte ni clé (même accès que la page kick.com).

1. https://kick.com/api/v2/channels/<chaîne> donne l'identifiant du salon de chat ;
2. https://web.kick.com/api/v1/realtime/connection donne l'adresse du serveur temps réel
   (Centrifugo depuis fin 2026) et /realtime/auth/connection un jeton de visiteur ;
3. on s'abonne au canal "chatrooms.<id>.v2" et on reçoit les messages.
Les API de kick.com sont derrière Cloudflare : si Python est refusé, on retente
avec curl (présent sur Windows 10/11, macOS et Linux).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import uuid

import websocket  # websocket-client

from .chat_base import CONNECTED, BROWSER_UA, ChatClientBase, http_json, make_message, ssl_context
from .i18n import tr

log = logging.getLogger(__name__)

API_URL = "https://kick.com/api/v2/channels/{slug}"
REALTIME_URL = "https://web.kick.com/api/v1/realtime"
DEFAULT_WS_URL = "wss://realtime.us-east-1.platform.kick.com/connection/websocket"
CHAT_EVENT = "App\\Events\\ChatMessageEvent"

_EMOTE_RE = re.compile(r"\[emote:\d+:[^\]]*\]")
_ROLE_MAP = {
    "broadcaster": "broadcaster",
    "moderator": "moderator",
    "vip": "vip",
    "subscriber": "subscriber",
    "founder": "subscriber",
    "og": "vip",
}


def parse_kick_message(data: dict, channel: str) -> "ChatMessage | None":  # noqa: F821
    sender = data.get("sender") or {}
    username = sender.get("username") or ""
    if not username:
        return None
    roles = set()
    for badge in (sender.get("identity") or {}).get("badges") or []:
        role = _ROLE_MAP.get(str(badge.get("type", "")).lower())
        if role:
            roles.add(role)
    text = _EMOTE_RE.sub(" ", data.get("content") or "")
    return make_message("kick", sender.get("slug") or username, username, text, channel, roles)


def _curl_json(url: str, body: dict | None = None) -> dict:
    exe = shutil.which("curl.exe" if sys.platform == "win32" else "curl")
    if not exe:
        raise OSError("curl introuvable")
    cmd = [exe, "-s", "-f", "-m", "15", "-A", BROWSER_UA, "-H", "Accept: application/json"]
    if body is not None:
        cmd += ["-H", "Content-Type: application/json", "--data-binary", json.dumps(body)]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out = subprocess.run(cmd + [url], capture_output=True, timeout=20, creationflags=flags)
    if out.returncode != 0:
        raise OSError(f"curl a échoué (code {out.returncode})")
    return json.loads(out.stdout.decode("utf-8", errors="replace"))


def _kick_json(url: str, body: dict | None = None) -> dict:
    headers = {"Origin": "https://kick.com", "Referer": "https://kick.com/"}
    try:
        return http_json(url, body, headers)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429, 503):
            log.info("Kick refuse Python (%s), essai avec curl", exc.code)
            return _curl_json(url, body)
        raise


def _find_key(data, key: str):
    """Première valeur de "key" trouvée dans une réponse JSON (le format peut bouger)."""
    if isinstance(data, dict):
        if isinstance(data.get(key), str) and data[key]:
            return data[key]
        values = data.values()
    elif isinstance(data, list):
        values = data
    else:
        return None
    for v in values:
        found = _find_key(v, key)
        if found:
            return found
    return None


class KickChatClient(ChatClientBase):
    platform = "kick"
    label = "Kick"

    def __init__(self, channel, on_message, on_status=None, ws_url: str | None = None,
                 api_url: str = API_URL, realtime_url: str = REALTIME_URL,
                 chatroom_id: int | None = None, token: str | None = None):
        super().__init__(channel, on_message, on_status)
        self.ws_url, self.api_url, self.realtime_url = ws_url, api_url, realtime_url.rstrip("/")
        self.chatroom_id = chatroom_id
        self.token = token
        self._ws: websocket.WebSocket | None = None

    @staticmethod
    def normalize(channel: str) -> str:
        c = channel.strip()
        m = re.search(r"kick\.com/([^/?#\s]+)", c)
        if m:
            c = m.group(1)
        return c.lstrip("@").lower().replace("_", "-")

    def resolve_chatroom(self) -> int:
        if self.chatroom_id:
            return self.chatroom_id
        try:
            data = _kick_json(self.api_url.format(slug=self.channel))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise ValueError(tr("Chaîne Kick « {channel} » introuvable", channel=self.channel)) from exc
            raise
        room = (data.get("chatroom") or {}).get("id")
        if not room:
            raise ValueError(tr("Salon de chat Kick introuvable"))
        self.chatroom_id = int(room)
        return self.chatroom_id

    def _realtime(self) -> tuple[str, str | None]:
        """Adresse du serveur temps réel et jeton de visiteur."""
        if self.ws_url and self.token is not None:
            return self.ws_url, self.token
        client_id = str(uuid.uuid4())
        url = self.ws_url
        if not url:
            conn = _kick_json(f"{self.realtime_url}/connection", {
                "client": {"id": client_id, "type": "web"},
                "capabilities": {"accepted_providers": [{"provider": "centrifugo"}]},
            })
            url = _find_key(conn, "url") or DEFAULT_WS_URL
        token = self.token
        if token is None:
            auth = _kick_json(f"{self.realtime_url}/auth/connection", {"client_id": client_id})
            token = _find_key(auth, "token")
        return url, token

    def _connect_and_listen(self) -> None:
        room = self.resolve_chatroom()
        url, token = self._realtime()
        opts = {"sslopt": {"context": ssl_context()}} if url.startswith("wss") else {}
        self._ws = ws = websocket.create_connection(
            url, timeout=15, header=[f"User-Agent: {BROWSER_UA}"], origin="https://kick.com", **opts)
        try:
            connect = {"name": "js"}
            if token:
                connect["token"] = token
            ws.send(json.dumps({"id": 1, "connect": connect}))
            # Attentes courtes : sous Windows, abort() ne réveille pas toujours une lecture en cours.
            ws.settimeout(1)
            last = time.monotonic()
            while not self._stop.is_set():
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException as exc:
                    if time.monotonic() - last > 90:  # ping "{}" du serveur toutes les ~25 s
                        raise ConnectionError("Kick ne répond plus") from exc
                    continue
                last = time.monotonic()
                if not raw:
                    raise ConnectionError("connexion fermée par Kick")
                for line in raw.splitlines():  # plusieurs réponses par trame possible
                    if line.strip():
                        self._handle(ws, line, room)
        finally:
            self._ws = None
            try:
                ws.close(timeout=1)  # stop() n'attend le thread que 3 s
            except Exception:
                pass

    def _handle(self, ws, line: str, room: int) -> None:
        frame = json.loads(line)
        if not frame:  # ping du serveur : on répond par un pong vide
            ws.send("{}")
            return
        if frame.get("error"):
            raise ConnectionError(f"erreur Kick : {frame['error']}")
        if frame.get("id") == 1:  # connecté : abonnement au salon
            ws.send(json.dumps({"id": 2, "subscribe": {"channel": f"chatrooms.{room}.v2"}}))
        elif frame.get("id") == 2:
            self._status(tr("Connecté à {channel}", channel=self.channel), CONNECTED)
        push = frame.get("push") or {}
        if "disconnect" in push:
            raise ConnectionError(f"Kick a fermé la connexion : {push['disconnect']}")
        pub = push.get("pub")
        if pub:
            self._on_publication(pub.get("data"))

    def _on_publication(self, data) -> None:
        if isinstance(data, str):
            data = json.loads(data)
        if not isinstance(data, dict):
            return
        event = data.get("event") or data.get("name") or ""
        payload = data.get("data", data)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return
        if event == CHAT_EVENT or (not event and isinstance(payload, dict) and "sender" in payload):
            msg = parse_kick_message(payload, self.channel)
            if msg:
                self.emit(msg)

    def _interrupt(self) -> None:
        ws = self._ws
        if ws:
            ws.abort()
