"""File d'attente : synthèse puis lecture sur la carte son (simulée)."""

import copy
import time

import numpy as np
import pytest

from saumon_tts.commands import TTSRequest
from saumon_tts.config import DEFAULT_CONFIG
from saumon_tts.engine import SAMPLE_RATE
from saumon_tts.player import SpeechQueue, list_output_devices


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
    assert np.allclose(played["audio"][: 100], 0.25)  # 0,5 (modèle) x 0,5 (volume)


def test_volume_is_clipped(sq, fake_sd, cfg):
    cfg["audio"]["volume"] = 5  # limité à 1,5
    sq.add(req("fort"))
    assert fake_sd.wait_played(1)
    assert np.abs(fake_sd.played[0]["audio"]).max() <= 1.0


def test_speed_and_temperature_passed(sq, fake_sd, fake_model, cfg):
    cfg["audio"]["speed"] = 1.3
    cfg["audio"]["temperature"] = 0.4
    cfg["audio"]["expressiveness"] = 0.7
    seen = {}
    real = sq.engine.synthesize
    sq.engine.synthesize = lambda *a, **k: seen.update(k) or real(*a, **k)
    sq.add(req("vite"))
    assert fake_sd.wait_played(1)
    assert fake_model.generate_calls[0]["temperature"] == 0.4
    assert seen["speed"] == 1.3 and seen["expressiveness"] == 0.7
    assert fake_model.generate_calls[0]["exaggeration"] == 0.7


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
