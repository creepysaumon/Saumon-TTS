"""Chat YouTube Live en lecture seule, sans clé d'API ni compte Google.

On lit le chat comme la page "chat en direct" de youtube.com :
1. la page /@chaîne/live donne la vidéo du live en cours ;
2. la page /live_chat?v=<vidéo> donne la version du client web et le jeton de suite ;
3. on interroge /youtubei/v1/live_chat/get_live_chat en boucle.
Ce n'est pas une API officielle : YouTube peut changer ce format.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.parse

from .i18n import tr
from .chat_base import CONNECTED, ChatClientBase, OfflineError, http_get, http_json, make_message

log = logging.getLogger(__name__)

BASE_URL = "https://www.youtube.com"
# Évite la page de consentement aux cookies servie en Europe
HEADERS = {"Accept-Language": "en-US,en;q=0.9", "Cookie": "SOCS=CAI; CONSENT=YES+1"}

_VIDEO_ID = r"[A-Za-z0-9_-]{11}"
_CANONICAL_RE = re.compile(r'<link rel="canonical" href="https://www\.youtube\.com/watch\?v=(' + _VIDEO_ID + ')"')
_CLIENT_VERSION_RE = re.compile(r'"INNERTUBE_CLIENT_VERSION"\s*:\s*"([^"]+)"|"clientVersion"\s*:\s*"([^"]+)"')
_API_KEY_RE = re.compile(r'"INNERTUBE_API_KEY"\s*:\s*"([^"]+)"')
_INITIAL_DATA_RE = re.compile(r"(?:window\s*\[\s*[\"']ytInitialData[\"']\s*\]|ytInitialData)\s*=\s*(\{.+?\})\s*;\s*(?:</script>|var |window)", re.S)


def parse_target(value: str) -> tuple[str, str]:
    """('video', id) ou ('page', chemin de la chaîne) à partir de ce que tape l'utilisateur."""
    v = value.strip()
    if "youtu" in v:
        url = urllib.parse.urlparse(v if "://" in v else "https://" + v)
        if url.netloc.endswith("youtu.be"):
            return "video", url.path.strip("/")[:11]
        q = urllib.parse.parse_qs(url.query)
        if q.get("v"):
            return "video", q["v"][0]
        m = re.match(r"/(?:live|shorts)/(" + _VIDEO_ID + ")", url.path)
        if m:
            return "video", m.group(1)
        path = url.path.rstrip("/")
        if path.endswith("/live") or path.endswith("/streams"):
            path = path.rsplit("/", 1)[0]
        return "page", path or "/"
    if v.startswith("UC") and len(v) == 24:
        return "page", f"/channel/{v}"
    return "page", "/@" + v.lstrip("@")


def runs_to_text(message: dict) -> str:
    """Texte d'un message YouTube. Les emojis (dont les emojis de chaîne) sont retirés."""
    if "simpleText" in message:
        return message["simpleText"]
    return "".join(run.get("text", " ") if "emoji" not in run else " " for run in message.get("runs", []))


def parse_chat_item(item: dict, channel: str):
    r = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
    if not r:
        return None
    name = (r.get("authorName") or {}).get("simpleText", "")
    display = name.lstrip("@")
    if not display:
        return None
    roles = set()
    for badge in r.get("authorBadges") or []:
        b = badge.get("liveChatAuthorBadgeRenderer") or {}
        icon = (b.get("icon") or {}).get("iconType", "")
        if icon == "OWNER":
            roles.add("broadcaster")
        elif icon == "MODERATOR":
            roles.add("moderator")
        elif "customThumbnail" in b:  # badge de membre de la chaîne
            roles.add("subscriber")
    text = runs_to_text(r.get("message") or {})
    return make_message("youtube", display, display, text, channel, roles)


def _find_continuation(node) -> tuple[str | None, int]:
    """Premier jeton de suite trouvé dans une liste "continuations"."""
    for cont in node or []:
        for key in ("invalidationContinuationData", "timedContinuationData",
                    "reloadContinuationData", "liveChatReplayContinuationData"):
            data = cont.get(key)
            if data and data.get("continuation"):
                return data["continuation"], int(data.get("timeoutMs") or 0)
    return None, 0


def parse_live_chat_page(html: str) -> tuple[str, str | None, str]:
    """(version du client, clé éventuelle, jeton de suite "tous les messages")."""
    m = _CLIENT_VERSION_RE.search(html)
    version = (m.group(1) or m.group(2)) if m else "2.20250101.00.00"
    key = _API_KEY_RE.search(html)
    data_m = _INITIAL_DATA_RE.search(html)
    if not data_m:
        raise OfflineError(tr("Chat YouTube indisponible"))
    data = json.loads(data_m.group(1))
    renderer = (data.get("contents") or {}).get("liveChatRenderer")
    if not renderer:
        raise OfflineError(tr("Chat YouTube désactivé ou live terminé"))
    token = None
    try:  # "Chat en direct" (tous les messages) plutôt que "Meilleurs messages"
        items = renderer["header"]["liveChatHeaderRenderer"]["viewSelector"][
            "sortFilterSubMenuRenderer"]["subMenuItems"]
        token = items[-1]["continuation"]["reloadContinuationData"]["continuation"]
    except (KeyError, IndexError, TypeError):
        pass
    if not token:
        token, _ = _find_continuation(renderer.get("continuations"))
    if not token:
        raise OfflineError(tr("Chat YouTube indisponible"))
    return version, key.group(1) if key else None, token


class YouTubeChatClient(ChatClientBase):
    platform = "youtube"
    label = "YouTube"
    min_poll_s = 1.0
    max_poll_s = 5.0

    def __init__(self, channel, on_message, on_status=None, base_url: str = BASE_URL):
        self.raw_target = channel.strip()
        super().__init__(channel, on_message, on_status)
        self.base_url = base_url.rstrip("/")

    @staticmethod
    def normalize(channel: str) -> str:
        return channel.strip()

    def find_live_video(self) -> str:
        kind, value = parse_target(self.raw_target)
        if kind == "video":
            return value
        html = http_get(f"{self.base_url}{value}/live?hl=en", HEADERS)
        if "consent.youtube.com" in html and "canonical" not in html:
            raise ConnectionError("YouTube affiche sa page de consentement aux cookies")
        m = _CANONICAL_RE.search(html)
        if not m:  # pas de live : YouTube renvoie la page de la chaîne
            raise OfflineError(tr("Pas de live YouTube en cours"))
        return m.group(1)

    def _connect_and_listen(self) -> None:
        video = self.find_live_video()
        html = http_get(f"{self.base_url}/live_chat?is_popout=1&hl=en&v={video}", HEADERS)
        version, key, token = parse_live_chat_page(html)
        url = f"{self.base_url}/youtubei/v1/live_chat/get_live_chat?prettyPrint=false"
        if key:
            url += f"&key={key}"
        context = {"client": {"clientName": "WEB", "clientVersion": version, "hl": "en", "gl": "US"}}
        first = True
        while not self._stop.is_set():
            resp = http_json(url, {"context": context, "continuation": token}, HEADERS)
            cont = (resp.get("continuationContents") or {}).get("liveChatContinuation")
            if not cont:
                raise OfflineError(tr("Live YouTube terminé"))
            if first:
                self._status(tr("Connecté à {channel}", channel=self.raw_target), CONNECTED)
            else:  # le premier lot contient l'historique : on ne relit pas les vieux messages
                for action in cont.get("actions") or []:
                    item = (action.get("addChatItemAction") or {}).get("item") or {}
                    msg = parse_chat_item(item, self.channel)
                    if msg:
                        self.emit(msg)
            first = False
            token, timeout_ms = _find_continuation(cont.get("continuations"))
            if not token:
                raise OfflineError(tr("Live YouTube terminé"))
            delay = min(max(timeout_ms / 1000, self.min_poll_s), self.max_poll_s)
            self._stop.wait(delay)
