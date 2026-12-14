"""Lecture progressive : un message de plusieurs morceaux commence à jouer avant la fin de sa synthèse."""

import copy
import threading
import time

import numpy as np
import pytest

from saumon_tts import player as player_mod
from saumon_tts.commands import TTSRequest
from saumon_tts.config import DEFAULT_CONFIG
from saumon_tts.engine import END_SECONDS, SAMPLE_RATE, Cancelled, split_text
from saumon_tts.player import SpeechQueue, can_start

# Plus de 250 caractères : plusieurs morceaux, sans changer le découpage habituel.
LONG = " ".join(f"Phrase numéro {i} du très long message, qui parle de tout et de rien." for i in range(8))


def wait_until(cond, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


# --------------------------------------------------------------------------- moment du départ
def test_can_start_when_the_rest_arrives_in_time():
    assert can_start(5.0, 1.0, 10, ())  # plus rien à attendre
    assert can_start(0.3, 2.0, 30, (30, 30))  # calcul 7 fois plus rapide que la lecture
    assert not can_start(1.8, 2.0, 30, (30,))  # presque aussi lent que la lecture : la suite serait en retard
    assert not can_start(0.5, 1.0, 15, (150,))  # début court, suite longue : elle ne serait pas prête
    assert can_start(0.3, 1.0, 15, (15, 30, 60))  # des morceaux qui grandissent suivent le rythme
    assert not can_start(0.0, 0.0, 0, (10,))


# --------------------------------------------------------------------------- moteur
def test_stream_gives_exactly_the_same_sound(engine, voice):
    for speed in (1.0, 1.3):
        whole = engine.synthesize(LONG, voice, speed=speed)
        pieces = list(engine.stream(LONG, voice, speed=speed))
        assert len(pieces) > 2
        np.testing.assert_array_equal(np.concatenate([p.audio for p in pieces]), whole)
        assert pieces[-1].audio.size == int(SAMPLE_RATE * END_SECONDS) and not pieces[-1].audio.any()


def test_stream_says_what_is_left(engine, voice):
    pieces = list(engine.stream(LONG, voice))[:-1]
    sizes = [len(c) for c in split_text(LONG, 250)]
    assert [p.chars for p in pieces] == sizes
    assert [p.left for p in pieces] == [tuple(sizes[i + 1:]) for i in range(len(sizes))]


def test_stream_with_a_sound_or_an_effect_is_one_piece(engine, voice):
    for text in ("(fart) salut. " + LONG, "(echo) " + LONG):
        pieces = list(engine.stream(text, voice))
        assert len(pieces) == 1 and pieces[0].left == ()


def test_stream_emotions_and_voices_still_progressive(engine, voice, light_voice, library):
    text = "(angry) " + LONG + " (vox:Plume) (normal) " + LONG
    pieces = list(engine.stream(text, voice, get_voice=library.get))
    np.testing.assert_array_equal(np.concatenate([p.audio for p in pieces]),
                                  engine.synthesize(text, voice, get_voice=library.get))
    assert len(pieces) > 4


def test_stream_keeps_the_lock_until_the_end_and_gives_it_back(engine, voice):
    pieces = engine.stream(LONG, voice)
    next(pieces)
    other = []
    t = threading.Thread(target=lambda: other.append(engine.lock.acquire(timeout=0.2)))
    t.start()
    t.join()
    assert other == [False]  # une voix ne peut pas changer au milieu d'un message
    pieces.close()
    t = threading.Thread(target=lambda: other.append(engine.lock.acquire(timeout=1) and engine.lock.release() is None))
    t.start()
    t.join()
    assert other[-1] is True


def test_stream_cancelled_between_pieces(engine, voice, fake_model):
    stop = threading.Event()
    pieces = engine.stream(LONG, voice, cancelled=stop.is_set)
    next(pieces)
    stop.set()
    with pytest.raises(Cancelled):
        list(pieces)
    assert len(fake_model.generate_calls) == 1


def test_card_failure_mid_message_does_not_repeat_what_was_heard(engine, fake_model, voice):
    engine.device, engine.device_label = "xpu", "GPU Intel (XPU)"
    fake_model.to("xpu")
    real = fake_model.generate
    calls = []

    def generate(text, cond, instruction=""):
        calls.append(text)
        if len(calls) == 2:
            fake_model.broken_devices = {"xpu"}
        return real(text, cond, instruction)

    fake_model.generate = generate
    pieces = list(engine.stream(LONG, voice))
    chunks = split_text(LONG, 250)
    assert engine.device == "cpu"
    assert calls == [chunks[0], chunks[1], *chunks[1:]]  # le 2e refait sur le processeur, pas le 1er
    assert len(pieces) == len(chunks) + 1


# --------------------------------------------------------------------------- lecture
@pytest.fixture
def cfg():
    return copy.deepcopy(DEFAULT_CONFIG)


@pytest.fixture
def events():
    return []


@pytest.fixture
def sq(engine, library, voice, cfg, events):
    return SpeechQueue(engine, library, lambda: cfg, lambda kind, text: events.append((kind, text)))


@pytest.fixture
def realistic(fake_model, monkeypatch):
    """Modèle qui parle à 14 caractères par seconde et calcule `delay` s par morceau."""
    state = {"delay": 0.05, "done": []}
    real = fake_model.generate

    def generate(text, cond, instruction=""):
        real(text, cond, instruction)
        time.sleep(state["delay"])
        state["done"].append(time.monotonic())
        return np.full(int(48000 * len(text) / 14), 0.5, dtype=np.float32)

    fake_model.generate = generate
    return state


def req(text, voice="Saumon"):
    return TTSRequest("viewer", "Viewer", voice, text)


def test_long_message_starts_before_the_end_of_its_synthesis(sq, fake_sd, realistic):
    fake_sd.speed = 20  # lecture 20 fois plus rapide que le temps réel
    realistic["delay"] = 0.2
    sq.add(req(LONG))
    assert fake_sd.wait_played(1)
    started = time.monotonic()
    assert fake_sd.played[0].get("stream")
    count = len(split_text(LONG, 250))
    assert wait_until(lambda: len(realistic["done"]) == count)
    assert started < realistic["done"][-1]  # on entendait déjà le début
    assert wait_until(lambda: not fake_sd.streams[0].active and fake_sd.streams[0].closed)
    expected = sum(int(48000 * len(c) / 14) for c in split_text(LONG, 250))
    assert np.count_nonzero(fake_sd.played[0]["audio"]) == expected  # tout le message, rien de plus


def test_progressive_sound_matches_the_whole_message(sq, fake_sd, realistic, engine, voice, cfg):
    cfg["audio"]["volume"] = 1.0
    sq.add(req(LONG))
    assert wait_until(lambda: fake_sd.streams and fake_sd.streams[0].closed)
    heard = np.trim_zeros(fake_sd.played[0]["audio"])
    whole = np.trim_zeros(np.concatenate([p.audio for p in engine.stream(LONG, voice)]))
    np.testing.assert_array_equal(heard, whole)  # assez rapide : aucun trou


def test_short_message_plays_in_one_go(sq, fake_sd, realistic):
    sq.add(req("salut tout le monde"))
    assert fake_sd.wait_played(1)
    assert not fake_sd.played[0].get("stream") and fake_sd.streams == []


def test_slow_synthesis_never_leaves_a_hole(sq, fake_sd, fake_model, cfg):
    """Calcul deux fois plus lent que la lecture : la lecture ne démarre que lorsque la suite
    arrivera à temps (au pire, à la fin de la synthèse), jamais avec un blanc au milieu."""
    cfg["audio"]["volume"] = 1.0
    fake_sd.speed = 1  # temps réel : le calcul (2 fois la durée du son) est plus lent que la lecture

    def slow(text, cond, instruction=""):
        seconds = len(text) / 14 / 20
        time.sleep(2 * seconds)
        return np.full(int(48000 * seconds), 0.5, dtype=np.float32)

    fake_model.generate = slow
    sq.add(req(LONG))
    assert fake_sd.wait_played(1, timeout=30)
    assert wait_until(lambda: not fake_sd.streams or fake_sd.streams[0].closed)
    if fake_sd.streams:
        heard = np.trim_zeros(fake_sd.played[0]["audio"])
        gaps = np.diff(np.flatnonzero(heard))
        assert gaps.max() <= int(SAMPLE_RATE * 0.15) + 1  # seulement les pauses voulues


def test_skip_during_progressive_playback(sq, fake_sd, realistic, fake_model, events):
    fake_sd.speed = 1
    realistic["delay"] = 0.3
    sq.add(req(LONG))
    assert fake_sd.wait_played(1, timeout=20) and fake_sd.played[0].get("stream")
    sq.skip()
    assert wait_until(lambda: fake_sd.streams[0].aborted, timeout=2)
    calls = len(fake_model.generate_calls)
    time.sleep(0.5)
    assert len(fake_model.generate_calls) == calls  # la synthèse s'est arrêtée aussi
    sq.add(req("et le suivant"))
    assert fake_sd.wait_played(2)


def test_error_mid_message_ends_it_and_the_queue_goes_on(sq, fake_sd, realistic, fake_model, events):
    fake_model.fail_on = "numéro 6"
    sq.add(req(LONG))
    assert wait_until(lambda: any(k == "error" for k, _ in events))
    assert wait_until(lambda: fake_sd.streams and fake_sd.streams[0].closed)
    assert np.count_nonzero(fake_sd.played[0]["audio"]) > 0  # le début a été entendu
    sq.add(req("et le suivant"))
    assert fake_sd.wait_played(2)


def test_stuck_output_does_not_block_the_queue(sq, fake_sd, realistic, events, monkeypatch):
    monkeypatch.setattr(player_mod, "STUCK_SECONDS", 0.3)
    fake_sd.frozen = True
    sq.add(req(LONG))
    assert wait_until(lambda: any(k == "error" for k, _ in events))
    fake_sd.frozen = False
    sq.add(req("et le suivant"))
    assert fake_sd.wait_played(2)


def test_output_unplugged_is_tried_again(sq, fake_sd, realistic):
    fake_sd.refuse_streams = 1
    sq.add(req(LONG))
    assert wait_until(lambda: fake_sd.streams and fake_sd.streams[0].closed)
    assert fake_sd.restarts == 1


def test_progressive_messages_never_overlap(sq, fake_sd, realistic):
    for _ in range(3):
        sq.add(req(LONG))
    assert wait_until(lambda: len(fake_sd.streams) == 3 and all(s.closed for s in fake_sd.streams), timeout=20)
    assert fake_sd.overlaps == 0


def test_queue_never_holds_more_than_before(sq, fake_sd, realistic, monkeypatch):
    """Au plus AHEAD messages fabriqués d'avance, comme avant la lecture progressive."""
    fake_sd.play_seconds = 30
    for i in range(6):
        sq.add(req(f"message {i}"))
    assert fake_sd.wait_played(1)
    time.sleep(0.5)
    assert len(realistic["done"]) == 1 + player_mod.AHEAD
