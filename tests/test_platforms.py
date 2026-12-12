"""Chats Kick, YouTube et TikTok : analyse des messages et clients complets contre de faux serveurs."""

import json
import queue
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest

from saumon_tts import kick_chat, tiktok_chat, youtube_chat
from saumon_tts.chat_base import ChatClientBase, OfflineError
from saumon_tts.commands import CommandProcessor
from saumon_tts.config import DEFAULT_CONFIG

from .fake_servers import FakeCentrifugoServer, FakeHttpServer


def collect():
    q: "queue.Queue" = queue.Queue()
    statuses: list[str] = []
    return q, statuses


def wait_for(cond, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


# =========================================================================== Kick
def kick_data(username="Alice", content="!tts salut", badges=(), slug=None):
    return {
        "id": "x", "chatroom_id": 42, "content": content, "type": "message",
        "sender": {"id": 1, "username": username, "slug": slug or username.lower(),
                   "identity": {"color": "#fff", "badges": [{"type": b, "text": b} for b in badges]}},
    }


def test_kick_parse_roles_and_emotes():
    m = kick_chat.parse_kick_message(kick_data("Le_Saumon", "!tts [emote:37226:KEKW] salut [emote:1:x]",
                                               ["moderator", "subscriber"], "le-saumon"), "machaine")
    assert m.platform == "kick" and m.user == "le-saumon" and m.display_name == "Le_Saumon"
    assert m.text.split() == ["!tts", "salut"]
    assert m.is_moderator and m.is_subscriber and not m.is_broadcaster
    owner = kick_chat.parse_kick_message(kick_data(badges=["broadcaster"]), "alice")
    assert owner.is_broadcaster and owner.is_moderator
    vip = kick_chat.parse_kick_message(kick_data(badges=["vip"]), "c")
    assert vip.is_vip and not vip.is_moderator
    assert kick_chat.parse_kick_message({"content": "x"}, "c") is None


@pytest.mark.parametrize("value,slug", [
    ("MaChaine", "machaine"), ("https://kick.com/Ma_Chaine", "ma-chaine"), ("@truc", "truc"),
])
def test_kick_normalize(value, slug):
    assert kick_chat.KickChatClient.normalize(value) == slug


@pytest.fixture
def centrifugo():
    server = FakeCentrifugoServer()
    yield server
    server.close()


def test_kick_end_to_end(centrifugo):
    q, statuses = collect()
    c = kick_chat.KickChatClient("MaChaine", q.put, statuses.append, ws_url=centrifugo.url,
                                 chatroom_id=42, token="jeton")
    c.start()
    try:
        assert centrifugo.expect("connect")["connect"] == {"name": "js", "token": "jeton"}
        assert centrifugo.expect("subscribe")["subscribe"]["channel"] == "chatrooms.42.v2"
        assert wait_for(lambda: "Connecté à machaine" in statuses)
        centrifugo.send_event("chatrooms.42.v2", kick_chat.CHAT_EVENT, kick_data("Bob", "!tts coucou", ["og"]))
        m = q.get(timeout=5)
        assert (m.user, m.text, m.platform, m.is_vip) == ("bob", "!tts coucou", "kick", True)
        # variantes d'enveloppe : "data" déjà décodé, ou message brut
        centrifugo.publish("chatrooms.42.v2", {"event": kick_chat.CHAT_EVENT, "data": kick_data("Cid", "!tts a")})
        centrifugo.publish("chatrooms.42.v2", kick_data("Dan", "!tts b"))
        assert [q.get(timeout=5).user for _ in range(2)] == ["cid", "dan"]
        centrifugo.send_event("chatrooms.42.v2", "App\\Events\\UserBannedEvent", {"x": 1})  # ignoré
        centrifugo.send_raw("{}")  # ping -> pong
        assert centrifugo.expect("pong") == {}
        assert q.empty()
        # coupure : reconnexion et nouvel abonnement
        centrifugo.drop_all()
        assert centrifugo.expect("subscribe", timeout=8)
    finally:
        c.stop()
    assert not c.running and statuses[-1] == "Déconnecté"


def test_kick_realtime_handshake(centrifugo):
    """Adresse du serveur et jeton visiteur demandés à l'API temps réel de Kick."""
    http = FakeHttpServer()
    http.routes[("POST", "/api/v1/realtime/connection")] = lambda b, q: (200, json.dumps(
        {"data": {"connections": [{"credentials": {"url": centrifugo.url}, "provider": "centrifugo"}],
                  "mode": "websocket"}, "message": "success"}))
    http.routes[("POST", "/api/v1/realtime/auth/connection")] = lambda b, q: (200, json.dumps(
        {"data": {"token": "visiteur-" + b["client_id"][:4]}}))
    try:
        c = kick_chat.KickChatClient("c", lambda m: None, realtime_url=http.url + "/api/v1/realtime",
                                     chatroom_id=7)
        c.start()
        try:
            token = centrifugo.expect("connect")["connect"]["token"]
            assert token.startswith("visiteur-")
            assert centrifugo.expect("subscribe")["subscribe"]["channel"] == "chatrooms.7.v2"
        finally:
            c.stop()
        bodies = {p: b for m, p, b in http.requests}
        conn = bodies["/api/v1/realtime/connection"]
        assert conn["client"]["type"] == "web"
        assert conn["client"]["id"] == bodies["/api/v1/realtime/auth/connection"]["client_id"]
    finally:
        http.close()


def test_kick_server_error_reconnects(centrifugo):
    statuses = []
    c = kick_chat.KickChatClient("c", lambda m: None, statuses.append, ws_url=centrifugo.url,
                                 chatroom_id=1, token="")
    c.start()
    try:
        assert "token" not in centrifugo.expect("connect")["connect"]
        centrifugo.expect("subscribe")
        centrifugo.send_raw(json.dumps({"push": {"disconnect": {"code": 3500, "reason": "bye"}}}))
        assert centrifugo.expect("connect", timeout=8)
    finally:
        c.stop()


def test_kick_resolves_chatroom_from_api():
    http = FakeHttpServer()
    http.routes[("GET", "/api/v2/channels/machaine")] = lambda b, q: (200, json.dumps({"chatroom": {"id": 777}}))
    try:
        c = kick_chat.KickChatClient("MaChaine", lambda m: None, api_url=http.url + "/api/v2/channels/{slug}")
        assert c.resolve_chatroom() == 777
        bad = kick_chat.KickChatClient("inconnu", lambda m: None, api_url=http.url + "/api/v2/channels/{slug}")
        with pytest.raises(ValueError, match="introuvable"):
            bad.resolve_chatroom()
    finally:
        http.close()


def test_kick_falls_back_to_curl_when_blocked(monkeypatch):
    http = FakeHttpServer()
    http.routes[("GET", "/api/v2/channels/c")] = lambda b, q: (403, "Just a moment...")
    monkeypatch.setattr(kick_chat, "_curl_json", lambda url, body=None: {"chatroom": {"id": 5}})
    try:
        c = kick_chat.KickChatClient("c", lambda m: None, api_url=http.url + "/api/v2/channels/{slug}")
        assert c.resolve_chatroom() == 5
    finally:
        http.close()


# =========================================================================== YouTube
@pytest.mark.parametrize("value,expected", [
    ("@MaChaine", ("page", "/@MaChaine")),
    ("MaChaine", ("page", "/@MaChaine")),
    ("https://www.youtube.com/@MaChaine", ("page", "/@MaChaine")),
    ("youtube.com/@MaChaine/live", ("page", "/@MaChaine")),
    ("https://www.youtube.com/channel/UCabcdefghijklmnopqrstuv", ("page", "/channel/UCabcdefghijklmnopqrstuv")),
    ("UCabcdefghijklmnopqrstuv", ("page", "/channel/UCabcdefghijklmnopqrstuv")),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=1", ("video", "dQw4w9WgXcQ")),
    ("https://youtu.be/dQw4w9WgXcQ", ("video", "dQw4w9WgXcQ")),
    ("https://www.youtube.com/live/dQw4w9WgXcQ?si=x", ("video", "dQw4w9WgXcQ")),
])
def test_youtube_parse_target(value, expected):
    assert youtube_chat.parse_target(value) == expected


def yt_item(name="@Alice", text="!tts salut", badges=(), emoji=False, paid=False):
    runs = [{"text": text}]
    if emoji:
        runs = [{"text": "!tts "}, {"emoji": {"emojiId": "x", "isCustomEmoji": True}}, {"text": " bravo"}]
    b = []
    for kind in badges:
        if kind == "member":
            b.append({"liveChatAuthorBadgeRenderer": {"customThumbnail": {"thumbnails": []}, "tooltip": "Member"}})
        else:
            b.append({"liveChatAuthorBadgeRenderer": {"icon": {"iconType": kind}, "tooltip": kind}})
    renderer = {"message": {"runs": runs}, "authorName": {"simpleText": name}, "authorBadges": b,
                "authorExternalChannelId": "UC1", "id": "m"}
    key = "liveChatPaidMessageRenderer" if paid else "liveChatTextMessageRenderer"
    return {key: renderer}


def test_youtube_parse_item():
    m = youtube_chat.parse_chat_item(yt_item("@Le Saumon", badges=["MODERATOR", "member"]), "c")
    assert (m.platform, m.user, m.display_name, m.text) == ("youtube", "le saumon", "Le Saumon", "!tts salut")
    assert m.is_moderator and m.is_subscriber and not m.is_broadcaster
    assert youtube_chat.parse_chat_item(yt_item(badges=["OWNER"]), "c").is_broadcaster
    assert youtube_chat.parse_chat_item(yt_item(badges=["VERIFIED"]), "c").badges == set()
    assert youtube_chat.parse_chat_item(yt_item(emoji=True), "c").text.split() == ["!tts", "bravo"]
    assert youtube_chat.parse_chat_item(yt_item(paid=True), "c").text == "!tts salut"
    assert youtube_chat.parse_chat_item({"liveChatViewerEngagementMessageRenderer": {}}, "c") is None


def live_chat_page(with_chat=True):
    renderer = {
        "continuations": [{"invalidationContinuationData": {"continuation": "TOP", "timeoutMs": 5000}}],
        "header": {"liveChatHeaderRenderer": {"viewSelector": {"sortFilterSubMenuRenderer": {"subMenuItems": [
            {"title": "Top chat", "continuation": {"reloadContinuationData": {"continuation": "TOP"}}},
            {"title": "Live chat", "continuation": {"reloadContinuationData": {"continuation": "ALL"}}},
        ]}}}},
    }
    data = {"contents": {"liveChatRenderer": renderer} if with_chat else {"messageRenderer": {}}}
    return ('<html><script>ytcfg.set({"INNERTUBE_API_KEY":"KEY123","INNERTUBE_CLIENT_VERSION":"2.20261201.01.00"});'
            f'</script><script>window["ytInitialData"] = {json.dumps(data)};</script></html>')


def test_youtube_parse_live_chat_page():
    assert youtube_chat.parse_live_chat_page(live_chat_page()) == ("2.20261201.01.00", "KEY123", "ALL")
    with pytest.raises(OfflineError):
        youtube_chat.parse_live_chat_page(live_chat_page(with_chat=False))


class FakeYouTube:
    def __init__(self, live=True):
        self.http = FakeHttpServer()
        self.live = live
        self.batches: "queue.Queue[list]" = queue.Queue()
        self.tokens: list[str] = []
        self.n = 0
        r = self.http.routes
        r[("GET", "/@MaChaine/live")] = self._channel
        r[("GET", "/@machaine/live")] = self._channel
        r[("GET", "/live_chat")] = lambda b, q: (200, live_chat_page())
        r[("POST", "/youtubei/v1/live_chat/get_live_chat")] = self._poll

    def _channel(self, body, query):
        if not self.live:
            return 200, '<link rel="canonical" href="https://www.youtube.com/channel/UC123">'
        return 200, '<html><link rel="canonical" href="https://www.youtube.com/watch?v=abcdefghijk"></html>'

    def _poll(self, body, query):
        self.tokens.append(body["continuation"])
        assert body["context"]["client"]["clientVersion"] == "2.20261201.01.00"
        self.n += 1
        try:
            items = self.batches.get_nowait()
        except queue.Empty:
            items = []
        actions = [{"addChatItemAction": {"item": it}} for it in items]
        cont = {"actions": actions, "continuations": [
            {"invalidationContinuationData": {"continuation": f"C{self.n}", "timeoutMs": 10}}]}
        return 200, json.dumps({"continuationContents": {"liveChatContinuation": cont}})

    def close(self):
        self.http.close()


def test_youtube_end_to_end():
    yt = FakeYouTube()
    yt.batches.put([yt_item("@Vieux", "!tts ancien message")])  # historique : jamais lu
    q, statuses = collect()
    c = youtube_chat.YouTubeChatClient("@MaChaine", q.put, statuses.append, base_url=yt.http.url)
    c.min_poll_s = 0.01
    c.start()
    try:
        assert wait_for(lambda: any("Connecté" in s for s in statuses))
        yt.batches.put([yt_item("@Alice", "!tts bonjour", ["member"]), yt_item("@Bob", "salut")])
        m1, m2 = q.get(timeout=5), q.get(timeout=5)
        assert (m1.user, m1.text, m1.is_subscriber) == ("alice", "!tts bonjour", True)
        assert m2.user == "bob"
        assert yt.tokens[0] == "ALL" and yt.tokens[1] == "C1"  # "Chat en direct", puis jeton suivant
        assert q.empty()
        assert any("/live_chat?" in p and "v=abcdefghijk" in p for _, p, _ in yt.http.requests)
    finally:
        c.stop()
        yt.close()


def test_youtube_offline_retries_quietly():
    yt = FakeYouTube(live=False)
    q, statuses = collect()
    c = youtube_chat.YouTubeChatClient("machaine", q.put, statuses.append, base_url=yt.http.url)
    c.start()
    try:
        assert wait_for(lambda: any("Pas de live YouTube" in s for s in statuses))
        assert c.running
    finally:
        c.stop()
        yt.close()


# =========================================================================== TikTok
def tt_event(login="alice", nick="Alice", text="!tts salut", mod=False, sub=False, anchor=False):
    return SimpleNamespace(
        user=SimpleNamespace(display_id=login, nickname=nick, is_moderator=False),
        user_identity=SimpleNamespace(is_moderator_of_anchor=mod, is_subscriber_of_anchor=sub, is_anchor=anchor),
        content=text,
    )


def test_tiktok_parse_comment():
    m = tiktok_chat.parse_comment(tt_event(mod=True, sub=True), "machaine")
    assert (m.platform, m.user, m.display_name, m.text) == ("tiktok", "alice", "Alice", "!tts salut")
    assert m.is_moderator and m.is_subscriber and not m.is_broadcaster
    assert tiktok_chat.parse_comment(tt_event(anchor=True), "x").is_broadcaster
    assert tiktok_chat.parse_comment(tt_event(login="machaine"), "machaine").is_broadcaster
    assert tiktok_chat.parse_comment(SimpleNamespace(user=None, content="x"), "c") is None


@pytest.fixture
def fake_tiktoklive(monkeypatch):
    """Faux module TikTokLive : connect() émet ConnectEvent puis les commentaires de la file."""
    state = SimpleNamespace(comments=queue.Queue(), offline=False, clients=[])

    class UserOfflineError(Exception):
        pass

    class UserNotFoundError(Exception):
        pass

    class ConnectEvent:
        pass

    class CommentEvent:
        pass

    class FakeClient:
        def __init__(self, unique_id):
            self.unique_id = unique_id
            self.listeners = {}
            self._stop = None
            state.clients.append(self)

        def add_listener(self, event, fn):
            self.listeners[event] = fn

        async def connect(self):
            import asyncio

            if state.offline:
                raise UserOfflineError()
            self._stop = asyncio.Event()
            await self.listeners[ConnectEvent](ConnectEvent())
            while not self._stop.is_set():
                try:
                    ev = state.comments.get_nowait()
                    await self.listeners[CommentEvent](ev)
                except queue.Empty:
                    await asyncio.sleep(0.01)

        async def disconnect(self):
            if self._stop:
                self._stop.set()

    root = types.ModuleType("TikTokLive")
    root.TikTokLiveClient = FakeClient
    client_pkg = types.ModuleType("TikTokLive.client")
    errors = types.ModuleType("TikTokLive.client.errors")
    errors.UserOfflineError, errors.UserNotFoundError = UserOfflineError, UserNotFoundError
    events = types.ModuleType("TikTokLive.events")
    events.ConnectEvent, events.CommentEvent = ConnectEvent, CommentEvent
    for name, mod in {"TikTokLive": root, "TikTokLive.client": client_pkg,
                      "TikTokLive.client.errors": errors, "TikTokLive.events": events}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return state


def test_tiktok_end_to_end(fake_tiktoklive):
    q, statuses = collect()
    c = tiktok_chat.TikTokChatClient("@MaChaine", q.put, statuses.append)
    c.start()
    try:
        assert wait_for(lambda: "Connecté à @machaine" in statuses)
        assert fake_tiktoklive.clients[0].unique_id == "@machaine"
        fake_tiktoklive.comments.put(tt_event("bob", "Bob", "!tts coucou", mod=True))
        m = q.get(timeout=5)
        assert (m.user, m.text, m.is_moderator) == ("bob", "!tts coucou", True)
    finally:
        c.stop()
    assert not c.running and statuses[-1] == "Déconnecté"


def test_tiktok_offline(fake_tiktoklive):
    fake_tiktoklive.offline = True
    q, statuses = collect()
    c = tiktok_chat.TikTokChatClient("machaine", q.put, statuses.append)
    c.start()
    try:
        assert wait_for(lambda: any("Pas de live TikTok" in s for s in statuses))
    finally:
        c.stop()


# =========================================================================== commun
def test_empty_channel_refused():
    for cls in (kick_chat.KickChatClient, youtube_chat.YouTubeChatClient, tiktok_chat.TikTokChatClient):
        with pytest.raises(ValueError):
            cls("  ", lambda m: None).start()


def test_handler_error_does_not_kill_client():
    class Dummy(ChatClientBase):
        label = "Test"

        def _connect_and_listen(self):
            from saumon_tts.chat_base import make_message

            self.emit(make_message("test", "a", "A", "x", "c", set()))
            self.emit(make_message("test", "b", "B", "y", "c", set()))
            self._stop.wait()

    got = []

    def handler(m):
        got.append(m.user)
        if m.user == "a":
            raise RuntimeError("boum")

    c = Dummy("c", handler)
    c.start()
    assert wait_for(lambda: got == ["a", "b"])
    c.stop()


def test_cooldown_is_per_platform():
    import copy
    from saumon_tts.chat_base import make_message

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["tts"]["user_cooldown_s"] = 60
    p = CommandProcessor(lambda: cfg, lambda: ["Saumon"])
    assert p.process(make_message("twitch", "alice", "Alice", "!tts un", "c", set()))[0]
    assert p.process(make_message("kick", "alice", "Alice", "!tts deux", "c", set()))[0]
    assert p.process(make_message("kick", "alice", "Alice", "!tts trois", "c", set()))[0] is None


def test_skip_command_works_for_mods_everywhere():
    import copy
    from saumon_tts.chat_base import make_message

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    p = CommandProcessor(lambda: cfg, lambda: ["Saumon"])
    for platform in ("kick", "youtube", "tiktok"):
        assert p.is_skip(make_message(platform, "m", "M", "!ttsskip", "c", {"moderator"}))
        assert p.is_skip(make_message(platform, "s", "S", "!ttsskip", "c", {"broadcaster"}))
        assert not p.is_skip(make_message(platform, "v", "V", "!ttsskip", "c", {"subscriber"}))
