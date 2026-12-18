"""File d'attente : synthèse puis lecture sur la carte son (simulée)."""

import copy
import time

import numpy as np
import pytest

from saumon_tts.commands import TTSRequest
from saumon_tts.config import DEFAULT_CONFIG
from saumon_tts.engine import SAMPLE_RATE
from saumon_tts import player as player_mod
from saumon_tts.player import LEAD_SECONDS, TAIL_SECONDS, SpeechQueue, find_output, list_output_devices


@pytest.fixture
def cfg():
    return copy.deepcopy(DEFAULT_CONFIG)


@pytest.fixture
def events():
    return []


@pytest.fixture
def sq(engine, library, voice, cfg, events):
    return SpeechQueue(engine, library, lambda: cfg, lambda kind, text: events.append((kind, text)))


def req(text, voice="Saumon", user="viewer"):
    return TTSRequest(user, user.capitalize(), voice, text)


def wait_until(cond, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_plays_in_order(sq, fake_sd, fake_model):
    for i in range(3):
        assert sq.add(req(f"message numéro {i}"))
    assert fake_sd.wait_played(3)
    assert [c["text"] for c in fake_model.generate_calls] == [f"message numéro {i}" for i in range(3)]
    assert all(p["sr"] == SAMPLE_RATE for p in fake_sd.played)


def test_events(sq, fake_sd, events):
    sq.add(req("bonjour"))
    assert fake_sd.wait_played(1)
    assert wait_until(lambda: ("idle", "") in events)
    kinds = [k for k, _ in events]
    assert kinds.index("info") < kinds.index("speaking") < kinds.index("idle")
    assert any("Viewer (Saumon) : bonjour" in t for k, t in events if k == "speaking")


def test_volume_and_device(sq, fake_sd, cfg):
    cfg["audio"]["volume"] = 0.5
    cfg["audio"]["output_device"] = 2
    sq.add(req("salut"))
    assert fake_sd.wait_played(1)
    played = fake_sd.played[0]
    assert played["device"] == 2
    lead = int(SAMPLE_RATE * LEAD_SECONDS)
    assert not played["audio"][:lead].any()  # la carte son se réveille avant la voix
    assert np.allclose(played["audio"][lead: lead + 100], 0.25)  # 0,5 (modèle) x 0,5 (volume)
    assert not played["audio"][-int(SAMPLE_RATE * TAIL_SECONDS):].any()


def test_volume_is_clipped(sq, fake_sd, cfg):
    cfg["audio"]["volume"] = 5  # limité à 1,5
    sq.add(req("fort"))
    assert fake_sd.wait_played(1)
    assert np.abs(fake_sd.played[0]["audio"]).max() <= 1.0


def test_speed_and_temperature_passed(sq, fake_sd, fake_model, cfg):
    cfg["audio"]["speed"] = 1.3
    cfg["audio"]["temperature"] = 0.4
    seen = {}
    real = sq.engine.stream
    sq.engine.stream = lambda *a, **k: seen.update(k) or real(*a, **k)
    sq.add(req("vite"))
    assert fake_sd.wait_played(1)
    assert seen["speed"] == 1.3 and seen["temperature"] == 0.4


def test_max_queue(sq, cfg, events, fake_sd):
    cfg["tts"]["max_queue"] = 2
    sq.set_paused(True)
    results = [sq.add(req(f"m{i}")) for i in range(6)]
    assert results[:2] == [True, True]
    assert results[-1] is False
    assert any("File pleine" in t for _, t in events)
    sq.set_paused(False)


def test_unknown_voice_is_skipped(sq, fake_sd, events):
    sq.add(req("perdu", voice="Inconnue"))
    sq.add(req("trouvé"))
    assert fake_sd.wait_played(1)
    assert ("error", "Voix introuvable : Inconnue") in events
    assert len(fake_sd.played) == 1


def test_synthesis_error_does_not_block_queue(sq, fake_sd, fake_model, events):
    fake_model.fail_on = "plante"
    sq.add(req("ça plante"))
    sq.add(req("ça marche"))
    assert fake_sd.wait_played(1)
    assert any(k == "error" and "Synthèse impossible" in t for k, t in events)


def test_playback_error_reported(sq, fake_sd, events):
    def broken(*a, **k):
        raise OSError("carte son débranchée")
    fake_sd.play = broken
    sq.add(req("aïe"))
    assert wait_until(lambda: any(k == "error" and "débranchée" in t for k, t in events))


def test_skip(sq, fake_sd):
    fake_sd.play_seconds = 30
    sq.add(req("très long message"))
    assert fake_sd.wait_played(1)
    t0 = time.monotonic()
    sq.skip()
    assert wait_until(lambda: fake_sd.stops == 1, timeout=2)
    assert time.monotonic() - t0 < 1


def test_clear(sq, fake_sd, events):
    fake_sd.play_seconds = 30
    for i in range(4):
        sq.add(req(f"m{i}"))
    assert fake_sd.wait_played(1)
    sq.clear()
    assert ("info", "File vidée") in events
    time.sleep(0.5)
    assert len(fake_sd.played) == 1
    assert sq.pending() == 0


def test_pause_and_resume(sq, fake_sd):
    sq.set_paused(True)
    sq.add(req("en pause"))
    time.sleep(0.5)
    assert fake_sd.played == []
    sq.set_paused(False)
    assert fake_sd.wait_played(1)


CABLE = "Câble virtuel (FakeAPI)"


def test_output_followed_by_name_when_numbers_change(sq, fake_sd, cfg):
    """Un casque branché avant le câble décale tous les numéros."""
    cfg["audio"]["output_device"] = CABLE
    fake_sd.outputs = ["Casque", "Haut-parleurs", "Câble virtuel"]
    sq.add(req("salut"))
    assert fake_sd.wait_played(1) and fake_sd.played[0]["device"] == 3


def test_output_plugged_back_is_found(sq, fake_sd, cfg, events):
    cfg["audio"]["output_device"] = CABLE
    fake_sd.outputs, fake_sd.plugged = ["Haut-parleurs"], ["Haut-parleurs", "Câble virtuel"]
    sq.add(req("salut"))
    assert fake_sd.wait_played(1) and fake_sd.played[0]["device"] == 2
    assert not any(kind == "error" for kind, _ in events)


def test_unplugged_output_uses_the_system_one_and_says_it_once(sq, fake_sd, cfg, events):
    cfg["audio"]["output_device"] = CABLE
    fake_sd.outputs = ["Haut-parleurs"]
    sq.add(req("un"))
    sq.add(req("deux"))
    assert fake_sd.wait_played(2) and [p["device"] for p in fake_sd.played] == [None, None]
    assert len([t for kind, t in events if kind == "error" and "introuvable" in t]) == 1


def test_output_lost_at_the_last_moment_is_tried_again(sq, fake_sd, monkeypatch):
    real, calls = fake_sd.play, []

    def play(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("Invalid device")
        real(*a, **k)

    monkeypatch.setattr(fake_sd, "play", play)
    sq.add(req("salut"))
    assert fake_sd.wait_played(1) and fake_sd.restarts == 1


def test_output_that_never_ends_does_not_block_the_queue(sq, fake_sd, events, monkeypatch):
    monkeypatch.setattr(player_mod, "STUCK_SECONDS", 0.1)
    fake_sd.play_seconds = 60
    sq.add(req("un"))
    sq.add(req("deux"))
    assert fake_sd.wait_played(2)
    assert any(kind == "error" and "ne répond pas" in t for kind, t in events)


def test_list_is_not_refreshed_while_playing(sq, fake_sd):
    fake_sd.play_seconds = 30
    sq.add(req("un"))
    assert fake_sd.wait_played(1)
    assert not sq.refresh_outputs() and fake_sd.restarts == 0
    sq.skip()
    assert wait_until(sq.refresh_outputs) and fake_sd.restarts == 1


@pytest.mark.parametrize("saved, index", [
    (None, None), ("", None), (12, 12), (99, None),
    ("Casque (MME)", 12), ("Casque (Windows WASAPI)", 40), ("casque", 12), ("Voicemeeter", 13),
    ("Casque USB (MME)", None), ("rien", None),
])
def test_find_output(saved, index):
    devices = [(12, "Casque (MME)"), (13, "Voicemeeter In 3 (VB-Audio) (MME)"), (40, "Casque (Windows WASAPI)")]
    found = find_output(saved, devices)
    assert (found[0] if found else None) == index


def test_list_output_devices(fake_sd):
    assert list_output_devices() == [(1, "Haut-parleurs (FakeAPI)"), (2, "Câble virtuel (FakeAPI)")]


def test_concurrent_sources_never_overlap(sq, fake_sd, cfg):
    """Multi-live : plusieurs chats ajoutent en même temps, la lecture reste une par une."""
    import threading

    cfg["tts"]["max_queue"] = 0  # pas de limite pour ce test
    fake_sd.play_seconds = 0.02
    barrier = threading.Barrier(4)

    def chat(platform):
        barrier.wait()
        for i in range(5):
            sq.add(req(f"{platform} message {i}", user=platform))

    threads = [threading.Thread(target=chat, args=(p,)) for p in ("twitch", "kick", "youtube", "tiktok")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake_sd.wait_played(20)
    assert fake_sd.overlaps == 0


def test_queue_limit_holds_with_concurrent_adds(sq, cfg, fake_sd):
    import threading

    sq.set_paused(True)  # rien ne sort de la file pendant le test
    cfg["tts"]["max_queue"] = 5
    results = []
    lock = threading.Lock()

    def chat():
        for i in range(10):
            ok = sq.add(req(f"message {i}"))
            with lock:
                results.append(ok)

    threads = [threading.Thread(target=chat) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    accepted = sum(results)
    # la synthèse peut déjà avoir sorti quelques messages de la file d'attente
    assert 5 <= accepted <= 5 + 4
    sq.set_paused(False)


# --------------------------------------------------------------------------- fils qui ne meurent jamais
def _broken_once(real):
    """Échoue au premier appel seulement."""
    calls = []

    def fn(*a, **k):
        calls.append(a)
        if len(calls) == 1:
            raise OSError("dossier verrouillé")
        return real(*a, **k)
    return fn


def test_voice_folder_error_does_not_kill_synthesis(sq, fake_sd, events):
    sq.library.get = _broken_once(sq.library.get)
    sq.add(req("perdu"))
    sq.add(req("entendu"))
    assert fake_sd.wait_played(1)
    assert any(k == "error" and "dossier verrouillé" in t for k, t in events)


@pytest.mark.parametrize("volume", ["fort", None, [1]])
def test_bad_volume_does_not_kill_playback(sq, fake_sd, cfg, events, volume):
    cfg["audio"]["volume"] = volume
    sq.add(req("perdu"))
    assert wait_until(lambda: any(k == "error" and "Lecture" in t for k, t in events))
    cfg["audio"]["volume"] = 1.0
    sq.add(req("entendu"))
    assert fake_sd.wait_played(1)


def test_event_handler_error_does_not_kill_threads(sq, fake_sd):
    def broken(kind, text):
        if kind != "info":
            raise RuntimeError("fenêtre fermée")
    sq.on_event = broken
    for i in range(3):
        sq.add(req(f"m{i}"))
    assert fake_sd.wait_played(3)


# --------------------------------------------------------------------------- passer pendant la synthèse
@pytest.fixture
def slow_model(fake_model):
    """Le modèle attend `gate` avant de rendre chaque phrase."""
    import threading

    fake_model.gate, fake_model.started = threading.Event(), threading.Event()
    real = fake_model.generate

    def generate(*a, **k):
        fake_model.started.set()
        assert fake_model.gate.wait(10)
        return real(*a, **k)
    fake_model.generate = generate
    return fake_model


def test_skip_during_synthesis(sq, fake_sd, slow_model):
    sq.add(req("Une phrase de spam. " * 40))  # plusieurs morceaux
    assert slow_model.started.wait(5)
    sq.skip()
    sq.add(req("la suite"))
    slow_model.gate.set()
    assert fake_sd.wait_played(1)
    time.sleep(0.2)
    texts = [c["text"] for c in slow_model.generate_calls]
    assert len(texts) == 2 and texts[-1] == "la suite"  # abandonné après le morceau en cours
    assert len(fake_sd.played) == 1


def test_skip_while_playing_keeps_the_next_message(sq, fake_sd, slow_model):
    fake_sd.play_seconds = 30
    slow_model.gate.set()
    sq.add(req("premier"))
    assert fake_sd.wait_played(1)
    slow_model.gate.clear()
    slow_model.started.clear()
    sq.add(req("second"))
    assert slow_model.started.wait(5)
    sq.skip()  # « premier » joue, « second » se prépare : seul le premier est passé
    assert wait_until(lambda: fake_sd.stops == 1, timeout=2)
    slow_model.gate.set()
    assert fake_sd.wait_played(2)


def test_clear_during_synthesis(sq, fake_sd, slow_model):
    sq.add(req("a"))
    sq.add(req("b"))
    assert slow_model.started.wait(5)
    sq.clear()
    slow_model.gate.set()
    sq.add(req("c"))
    assert fake_sd.wait_played(1)
    time.sleep(0.2)
    assert len(fake_sd.played) == 1 and slow_model.generate_calls[-1]["text"] == "c"


def test_skip_with_nothing_running_spares_the_next_message(sq, fake_sd):
    sq.skip()
    sq.add(req("bonjour"))
    assert fake_sd.wait_played(1)


def test_skip_while_paused(sq, fake_sd, fake_model):
    sq.set_paused(True)
    sq.add(req("un"))
    sq.add(req("deux"))
    assert wait_until(lambda: len(fake_model.generate_calls) == 2)
    sq.skip()
    sq.set_paused(False)
    assert fake_sd.wait_played(1)
    time.sleep(0.3)
    assert len(fake_sd.played) == 1


# --------------------------------------------------------------------------- fermeture de l'appli
def test_shutdown_during_playback_and_synthesis(sq, fake_sd, slow_model, events):
    """Fermeture pendant une lecture et une synthèse : la lecture est coupée, la synthèse
    s'arrête au morceau suivant, rien n'est plus accepté ni annoncé."""
    fake_sd.play_seconds = 30
    slow_model.gate.set()
    sq.add(req("premier"))
    assert fake_sd.wait_played(1)
    slow_model.gate.clear()
    slow_model.started.clear()
    sq.add(req("Une phrase longue. " * 40))
    assert slow_model.started.wait(5)
    before = len(events)
    sq.shutdown()
    assert wait_until(lambda: fake_sd.stops >= 1, timeout=2)  # lecture coupée
    slow_model.gate.set()
    assert wait_until(lambda: sq._jobs == [], timeout=5)
    assert len(slow_model.generate_calls) == 2  # « premier », puis un seul morceau du second
    assert not sq.add(req("trop tard")) and len(fake_sd.played) == 1
    assert not any(kind == "info" for kind, _ in events[before:])


def test_queue_full_under_many_chats(sq, fake_sd, slow_model, cfg, events):
    """Plusieurs chats ajoutent en même temps sur une file pleine : jamais plus que max_queue."""
    import threading

    cfg["tts"]["max_queue"] = 3
    accepted = []
    barrier = threading.Barrier(8)

    def chat(i):
        barrier.wait()
        accepted.append(sq.add(req(f"message {i}")))

    threads = [threading.Thread(target=chat, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert slow_model.started.wait(5)
    assert sum(accepted) <= 4  # 3 en attente + celui que le fil de synthèse a déjà pris
    assert any("File pleine" in text for _, text in events)
    slow_model.gate.set()
    assert fake_sd.wait_played(sum(accepted))


# --------------------------------------------------------------------------- mémoire rendue
def _watch_audio(sq, monkeypatch):
    import weakref

    refs = []
    real = sq._play

    def play(job):
        refs.append(weakref.ref(job.audio))
        return real(job)

    monkeypatch.setattr(sq, "_play", play)
    return refs


@pytest.mark.parametrize("ending", ["fin", "skip", "erreur", "fermeture"])
def test_message_sound_is_freed_once_played(sq, fake_sd, events, monkeypatch, ending):
    """Le son d'un message est rendu dès la fin de sa lecture, sans attendre le message suivant."""
    refs = _watch_audio(sq, monkeypatch)
    if ending == "erreur":
        def broken(*a, **k):
            raise RuntimeError("sortie en panne")
        fake_sd.play = broken
    if ending in ("skip", "fermeture"):
        fake_sd.play_seconds = 30
    sq.add(req("bonjour"))
    assert wait_until(lambda: refs)
    if ending == "skip":
        sq.skip()
    if ending == "fermeture":
        sq.shutdown()
    assert wait_until(lambda: refs[0]() is None, timeout=5)


# --------------------------------------------------------------------------- sortie gardée ouverte
def test_keep_open_uses_one_stream_for_all_messages(sq, fake_sd, cfg):
    cfg["audio"]["keep_open"] = True
    sq.add(req("premier"))
    sq.add(req("deuxième"))
    assert wait_until(lambda: sq.pending() == 0 and not sq._jobs)
    assert len(fake_sd.streams) == 1 and fake_sd.streams[0].active
    heard = fake_sd.streams[0].entry["audio"]
    lead = int(SAMPLE_RATE * LEAD_SECONDS)
    assert not heard[:lead].any()  # silence de réveil, une seule fois, à l'ouverture
    voiced = np.flatnonzero(heard)
    assert voiced.size and np.allclose(heard[voiced], 0.5 * 0.9)
    assert fake_sd.played == [fake_sd.streams[0].entry]  # pas de sounddevice.play


def test_keep_open_skip_and_unchecked(sq, fake_sd, cfg):
    cfg["audio"]["keep_open"] = True
    fake_sd.speed = 1.0  # lecture en temps réel : le temps de passer le message
    sq.add(req("un message assez long pour être passé pendant sa lecture"))
    assert wait_until(lambda: any(np.asarray(s.entry["audio"]).any() for s in fake_sd.streams))
    sq.skip()
    assert wait_until(lambda: not sq._jobs)
    stream = fake_sd.streams[0]
    assert stream.active  # passer ne ferme pas la sortie
    fake_sd.speed = 50.0
    cfg["audio"]["keep_open"] = False
    sq.add(req("salut"))
    assert fake_sd.wait_played(2)
    assert wait_until(lambda: stream.closed)


def test_keep_open_closed_on_shutdown(sq, fake_sd, cfg):
    cfg["audio"]["keep_open"] = True
    sq.add(req("salut"))
    assert wait_until(lambda: not sq._jobs and fake_sd.streams)
    sq.shutdown()
    assert fake_sd.streams[0].closed
