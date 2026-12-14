"""Socle commun des chats : indépendant de Twitch, rôles normalisés sans privilège de plus."""

import itertools
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from saumon_tts import chat_base
from saumon_tts.chat_base import ROLES, ChatClientBase, ChatMessage, make_message
from saumon_tts.commands import has_permission

ROOT = Path(__file__).resolve().parent.parent


def test_common_module_does_not_depend_on_any_platform():
    code = ("import sys; import saumon_tts.chat_base, saumon_tts.commands; "
            "bad = [m for m in sys.modules if m.split('.')[-1] in "
            "('twitch_chat', 'kick_chat', 'youtube_chat', 'tiktok_chat')]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_old_imports_still_work():
    from saumon_tts import twitch_chat

    assert twitch_chat.ChatMessage is ChatMessage and twitch_chat.Backoff is chat_base.Backoff
    assert twitch_chat.CONNECTED == chat_base.CONNECTED


# --------------------------------------------------------------------------- rôles
class OldRules:
    """Règles d'avant la normalisation (0.4.1), recopiées telles quelles : la référence."""

    def __init__(self, user, channel, tags, platform):
        self.user, self.channel, self.tags, self.platform = user, channel, tags, platform

    @property
    def badges(self):
        raw = self.tags.get("badges", "")
        return {b.split("/")[0] for b in raw.split(",") if b}

    @property
    def is_broadcaster(self):
        return "broadcaster" in self.badges or (self.platform == "twitch" and self.user == self.channel)

    @property
    def is_moderator(self):
        return self.is_broadcaster or self.tags.get("mod") == "1" or "moderator" in self.badges

    @property
    def is_vip(self):
        return "vip" in self.badges or "vip" in self.tags

    @property
    def is_subscriber(self):
        return self.tags.get("subscriber") == "1" or bool(self.badges & {"subscriber", "founder"})


BADGES = ["broadcaster/1", "moderator/1", "vip/1", "subscriber/12", "founder/0", "partner/1", "turbo/1",
          "Moderator/1", "staff/1", "admin/1"]


def _tag_sets():
    for n in range(0, 4):
        for badges in itertools.combinations(BADGES, n):
            for mod, sub, vip in itertools.product(("", "0", "1"), ("", "0", "1"), (False, True)):
                tags = {"badges": ",".join(badges)}
                if mod:
                    tags["mod"] = mod
                if sub:
                    tags["subscriber"] = sub
                if vip:
                    tags["vip"] = "1"
                yield tags


@pytest.mark.parametrize("platform", ["twitch", "kick", "youtube", "tiktok"])
def test_roles_match_previous_rules_exactly(platform):
    """Toutes les combinaisons de tags : exactement les mêmes droits qu'avant, ni plus ni moins."""
    checked = 0
    for tags in _tag_sets():
        for user in ("machaine", "viewer"):
            old = OldRules(user, "machaine", tags, platform)
            new = ChatMessage(user, user, "!tts x", "machaine", dict(tags), platform)
            for attr in ("is_broadcaster", "is_moderator", "is_vip", "is_subscriber"):
                assert getattr(new, attr) == getattr(old, attr), (platform, user, tags, attr)
            for level in ("everyone", "subscriber", "vip", "moderator", "broadcaster", "inconnu"):
                assert has_permission(new, level) == has_permission(old, level)
            checked += 1
    assert checked > 1000


@pytest.mark.parametrize("platform", ["kick", "youtube", "tiktok"])
def test_platform_roles_cannot_be_widened(platform):
    msg = make_message(platform, "Bob", "Bob", "!tts x", "chan", {"admin", "owner", "moderator"})
    assert msg.roles == {"moderator"}
    # Un pseudo identique à la chaîne ne donne rien hors de Twitch.
    assert not make_message(platform, "chan", "chan", "!tts x", "chan", set()).is_broadcaster
    # Des rôles donnés par le client priment sur des tags qui en diraient plus.
    msg = ChatMessage("bob", "Bob", "x", "chan", {"mod": "1", "badges": "broadcaster/1"}, platform, frozenset())
    assert not (msg.is_moderator or msg.is_broadcaster or msg.is_vip or msg.is_subscriber)


def test_roles_are_a_closed_set():
    assert ROLES == {"broadcaster", "moderator", "vip", "subscriber"}
    msg = ChatMessage("a", "a", "x", "c", {}, "kick", frozenset({"superuser", "vip"}))
    assert msg.roles == {"vip"}


# --------------------------------------------------------------------------- clients
class LoopClient(ChatClientBase):
    """Client fictif : chaque connexion échoue jusqu'à l'arrêt ; compte ses essais."""

    platform = label = "fictif"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tries = 0
        self.first = threading.Event()

    def _connect_and_listen(self):
        self.tries += 1
        self.first.set()
        raise ConnectionError("coupé")


def test_many_clients_reconnect_and_stop_independently(monkeypatch):
    """Plusieurs chats qui se reconnectent en même temps, puis s'arrêtent ensemble, sans s'attendre."""
    monkeypatch.setattr(chat_base.Backoff, "MAX", 0.01)
    clients = [LoopClient(f"chaine{i}", lambda m: None) for i in range(6)]
    for c in clients:
        c._backoff.delay = 0.001
        c.start()
    assert all(c.first.wait(5) for c in clients)
    for c in clients:
        c._stop.set()  # comme stop_all : tous prévenus avant d'attendre le premier
    for c in clients:
        c.stop()
        assert not c.running and c.state == chat_base.DISCONNECTED


def test_unexpected_error_does_not_kill_a_client():
    """Une erreur imprévue (pas seulement réseau) ne doit pas arrêter le fil pour toujours."""
    class Odd(ChatClientBase):
        label = "Test"

        def __init__(self, *a):
            super().__init__(*a)
            self.calls = 0

        def _connect_and_listen(self):
            self.calls += 1
            if self.calls == 2:
                self._stop.set()
            raise KeyError("format inattendu")

    c = Odd("x", lambda m: None)
    c._stop.wait = lambda seconds: None
    c._run()
    assert c.calls == 2


def test_twitch_survives_an_unexpected_error():
    """Avant le socle commun, seule une erreur réseau relançait Twitch : une autre arrêtait son fil."""
    from saumon_tts.twitch_chat import TwitchChatClient

    c = TwitchChatClient("x", lambda m: None)
    calls = []

    def odd():
        calls.append(1)
        if len(calls) == 2:
            c._stop.set()
        raise KeyError("format inattendu")

    c._connect_and_listen = odd
    c._stop.wait = lambda seconds: None
    c._run()
    assert len(calls) == 2


def test_stop_all_does_not_wait_for_each_chat_in_turn(monkeypatch):
    """Fermeture avec quatre chats dont le fil ne répond pas : une seule attente, pas quatre."""
    import time

    monkeypatch.setattr(chat_base, "STOP_SECONDS", 0.5)
    release = threading.Event()

    class Stuck(ChatClientBase):
        label = "bloqué"

        def _connect_and_listen(self):
            release.wait(10)  # n'écoute pas _interrupt()

    clients = [Stuck(f"c{i}", lambda m: None) for i in range(4)]
    for c in clients:
        c.start()
    t0 = time.monotonic()
    chat_base.stop_all(clients)
    elapsed = time.monotonic() - t0
    release.set()
    assert elapsed < 4 * 0.5 and all(c.state == chat_base.DISCONNECTED for c in clients)
