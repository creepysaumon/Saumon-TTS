"""Chat Twitch : analyse des lignes IRC et client complet contre un faux serveur."""

import queue
import socket
import threading
import time

import pytest

from saumon_tts.twitch_chat import ChatMessage, TwitchChatClient, _unescape, parse_privmsg


# --------------------------------------------------------------------------- analyse
def test_parse_full_privmsg():
    line = ("@badge-info=subscriber/8;badges=subscriber/6,premium/1;color=#FF0000;"
            "display-name=Le\\sSaumon;emotes=;mod=0;subscriber=1;user-id=42 "
            ":lesaumon!lesaumon@lesaumon.tmi.twitch.tv PRIVMSG #MaChaine :!tts salut à tous")
    m = parse_privmsg(line)
    assert m.user == "lesaumon"
    assert m.display_name == "Le Saumon"
    assert m.channel == "machaine"
    assert m.text == "!tts salut à tous"
    assert m.badges == {"subscriber", "premium"}
    assert m.is_subscriber and not m.is_moderator and not m.is_vip and not m.is_broadcaster


def test_parse_without_tags():
    m = parse_privmsg(":abc!abc@abc PRIVMSG #chan :hello :) world")
    assert m.user == "abc" and m.display_name == "abc" and m.text == "hello :) world" and m.tags == {}


def test_parse_action_me():
    m = parse_privmsg(":abc!abc@abc PRIVMSG #chan :\x01ACTION danse\x01")
    assert m.text == "danse"


@pytest.mark.parametrize("line", [
    ":tmi.twitch.tv 001 justinfan :Welcome",
    ":abc!abc@abc JOIN #chan",
    "@login=x :tmi.twitch.tv CLEARCHAT #chan :x",
    "PING :tmi.twitch.tv",
])
def test_parse_ignores_other_commands(line):
    assert parse_privmsg(line) is None


def test_unescape():
    assert _unescape(r"a\sb\:c\\d") == "a b;c\\d"
    assert _unescape("trail\\") == "trail\\"


def test_roles():
    def m(**tags):
        return ChatMessage("u", "U", "t", "chan", tags)
    assert m(badges="broadcaster/1").is_broadcaster and m(badges="broadcaster/1").is_moderator
    assert m(mod="1").is_moderator
    assert m(badges="vip/1").is_vip
    assert m(badges="founder/0").is_subscriber
    assert not m(badges="").is_subscriber


# --------------------------------------------------------------------------- faux serveur
class FakeIrcServer:
    """Serveur IRC minimal qui imite Twitch (sans TLS)."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        self.received: "queue.Queue[str]" = queue.Queue()
        self.connections: list[socket.socket] = []
        self.connected = threading.Event()
        self._closed = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self._closed:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.connections.append(conn)
            self.connected.set()
            threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def _read(self, conn):
        buf = b""
        while True:
            try:
                data = conn.recv(4096)
            except OSError:
                return
            if not data:
                return
            buf += data
            while b"\r\n" in buf:
                line, buf = buf.split(b"\r\n", 1)
                text = line.decode()
                if text.startswith("JOIN "):
                    chan = text.split()[1]
                    conn.sendall(f":justinfan!justinfan@justinfan.tmi.twitch.tv JOIN {chan}\r\n".encode())
                self.received.put(text)  # après la réponse : elle ne se mêle pas aux envois du test

    def send(self, line: str, conn_index: int = -1):
        self.connections[conn_index].sendall((line + "\r\n").encode())

    def expect(self, prefix: str, timeout: float = 5) -> str:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                line = self.received.get(timeout=0.1)
            except queue.Empty:
                continue
            if line.startswith(prefix):
                return line
        raise AssertionError(f"pas reçu de ligne commençant par {prefix!r}")

    def close(self):
        self._closed = True
        for c in self.connections:
            try:
                c.close()
            except OSError:
                pass
        self.sock.close()


@pytest.fixture
def server():
    s = FakeIrcServer()
    yield s
    s.close()


@pytest.fixture
def client_factory(server):
    clients = []

    def make(channel="MaChaine"):
        messages: "queue.Queue[ChatMessage]" = queue.Queue()
        statuses: list[str] = []
        c = TwitchChatClient(channel, messages.put, statuses.append,
                             host="127.0.0.1", port=server.port, use_tls=False)
        c.messages, c.statuses = messages, statuses
        clients.append(c)
        return c

    yield make
    for c in clients:
        c.stop()


def wait_for(cond, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_anonymous_handshake(server, client_factory):
    c = client_factory()
    c.start()
    assert server.expect("CAP REQ") == "CAP REQ :twitch.tv/tags twitch.tv/commands"
    assert server.expect("PASS") == "PASS SCHMOOPIIE"
    nick = server.expect("NICK")
    assert nick.startswith("NICK justinfan")  # connexion anonyme : aucun identifiant
    assert server.expect("JOIN") == "JOIN #machaine"
    assert wait_for(lambda: "Connecté à #machaine" in c.statuses)


def test_receives_messages(server, client_factory):
    c = client_factory()
    c.start()
    server.expect("JOIN")
    server.send("@badges=moderator/1;display-name=Modo;mod=1 :modo!modo@modo.tmi.twitch.tv PRIVMSG #machaine :!tts bonjour")
    m = c.messages.get(timeout=5)
    assert (m.user, m.display_name, m.text, m.is_moderator) == ("modo", "Modo", "!tts bonjour", True)


def test_messages_split_across_packets(server, client_factory):
    c = client_factory()
    c.start()
    server.expect("JOIN")
    conn = server.connections[-1]
    conn.sendall(b":a!a@a PRIVMSG #machaine :pre")
    time.sleep(0.1)
    conn.sendall(b"mier\r\n:b!b@b PRIVMSG #machaine :deuxi\xc3")
    time.sleep(0.1)
    conn.sendall(b"\xa8me\r\n")
    assert c.messages.get(timeout=5).text == "premier"
    # un caractère UTF-8 coupé en deux paquets peut être abîmé, mais le message arrive
    assert c.messages.get(timeout=5).user == "b"


def test_answers_ping(server, client_factory):
    c = client_factory()
    c.start()
    server.expect("JOIN")
    server.send("PING :tmi.twitch.tv")
    assert server.expect("PONG") == "PONG :tmi.twitch.tv"


def test_reconnects_when_twitch_asks(server, client_factory):
    c = client_factory()
    c.start()
    server.expect("JOIN")
    server.send(":tmi.twitch.tv RECONNECT")
    assert server.expect("JOIN", timeout=8) == "JOIN #machaine"
    assert len(server.connections) == 2


def test_reconnects_after_connection_lost(server, client_factory):
    c = client_factory()
    c.start()
    server.expect("JOIN")
    server.connections[-1].shutdown(socket.SHUT_RDWR)
    assert server.expect("JOIN", timeout=8)
    assert any("Reconnexion" in s for s in c.statuses)


def test_callback_error_does_not_kill_connection(server):
    calls = []

    def boom(m):
        calls.append(m.text)
        if m.text == "boom":
            raise RuntimeError("bug")

    c = TwitchChatClient("chan", boom, host="127.0.0.1", port=server.port, use_tls=False)
    c.start()
    try:
        server.expect("JOIN")
        server.send(":a!a@a PRIVMSG #chan :boom")
        server.send(":a!a@a PRIVMSG #chan :ok")
        assert wait_for(lambda: calls == ["boom", "ok"])
    finally:
        c.stop()


def test_stop(server, client_factory):
    c = client_factory()
    c.start()
    server.expect("JOIN")
    assert c.running
    c.stop()
    assert not c.running
    assert c.statuses[-1] == "Déconnecté"


def test_wait_is_reset_after_a_stable_connection(monkeypatch):
    from types import SimpleNamespace

    from saumon_tts import chat_base, twitch_chat

    now = [0.0]
    monkeypatch.setattr(chat_base, "time", SimpleNamespace(monotonic=lambda: now[0]))  # Backoff y vit
    backoff = twitch_chat.Backoff()
    assert [backoff.next() for _ in range(8)] == [1, 2, 4, 8, 16, 32, 60, 60]
    backoff.connected()
    now[0] += 10  # coupé aussitôt : on continue d'espacer
    assert backoff.next() == 60
    backoff.connected()
    now[0] += 3600
    backoff.connected()  # nouvel état « connecté » sans coupure : la durée compte depuis le début
    assert backoff.next() == 1


@pytest.mark.parametrize("platform", ["twitch", "kick"])
def test_run_waits_less_after_a_long_connection(monkeypatch, platform):
    """Boucle complète : trois échecs, une connexion d'une heure, puis une coupure."""
    from types import SimpleNamespace

    from saumon_tts import chat_base, twitch_chat
    from saumon_tts.kick_chat import KickChatClient

    now = [0.0]
    monkeypatch.setattr(chat_base, "time", SimpleNamespace(monotonic=lambda: now[0]))  # Backoff y vit
    client = (TwitchChatClient if platform == "twitch" else KickChatClient)("chan", lambda m: None)
    waits, tries = [], []

    def connect():
        tries.append(1)
        if len(tries) == 4:
            client._status("Connecté", twitch_chat.CONNECTED)
            now[0] += 3600
        raise ConnectionError("coupé")

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 5:
            client._stop.set()

    client._connect_and_listen = connect
    client._stop.wait = wait
    client._run()
    assert waits == [1, 2, 4, 1, 2]


def test_dead_connection_is_noticed(server, client_factory, monkeypatch):
    """Plus rien n'arrive, sans coupure annoncée : on interroge Twitch, puis on se reconnecte."""
    from saumon_tts import twitch_chat

    monkeypatch.setattr(twitch_chat, "QUIET_SECONDS", 0.3)
    monkeypatch.setattr(twitch_chat, "ANSWER_SECONDS", 0.3)
    c = client_factory()
    c.start()
    server.expect("JOIN")
    assert server.expect("PING") == "PING :saumon-tts"
    assert server.expect("JOIN", timeout=8)
    assert len(server.connections) == 2


def test_quiet_chat_stays_connected(server, client_factory, monkeypatch):
    from saumon_tts import twitch_chat

    monkeypatch.setattr(twitch_chat, "QUIET_SECONDS", 0.2)
    monkeypatch.setattr(twitch_chat, "ANSWER_SECONDS", 2)
    c = client_factory()
    c.start()
    server.expect("JOIN")
    for _ in range(3):
        server.expect("PING")
        server.send(":tmi.twitch.tv PONG tmi.twitch.tv :saumon-tts")
    server.send(":a!a@a PRIVMSG #machaine :toujours là")
    assert c.messages.get(timeout=5).text == "toujours là"
    assert len(server.connections) == 1


def test_empty_channel_refused():
    with pytest.raises(ValueError):
        TwitchChatClient("  #  ", lambda m: None).start()


def test_channel_normalized():
    assert TwitchChatClient("#MaChaine ", lambda m: None).channel == "machaine"
