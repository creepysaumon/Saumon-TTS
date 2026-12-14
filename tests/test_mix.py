"""Montage du message : silences, volume et effets autour des bruitages."""

import numpy as np
import pytest

from saumon_tts import mix, sounds
from saumon_tts.engine import SAMPLE_RATE as SR


def voice(level=0.3, seconds=0.5, silence=0.0):
    t = np.arange(int(SR * seconds)) / SR
    blank = np.zeros(int(SR * silence), np.float32)
    return np.concatenate([blank, (level * np.sin(2 * np.pi * 300 * t)).astype(np.float32), blank])


PAUSE = np.zeros(int(0.15 * SR), np.float32)
FART = mix.Sound("fart")


@pytest.fixture
def fart(monkeypatch):
    """Pet repérable (valeur 0,8 constante, 0,1 s) ; note ce qui a été demandé."""
    calls = []

    def make(name, sr, rng, **options):
        calls.append(options)
        return np.full(int(0.1 * sr), 0.8, np.float32)

    monkeypatch.setattr(sounds, "make_sound", make)
    return calls


def build(*groups, speed=1.0, stretch=lambda a, s: a, seed=0):
    return np.concatenate(mix.assemble(groups, speed, SR, stretch, np.random.default_rng(seed)))


def gaps(audio):
    """Silences de plus de 10 ms à l'intérieur du son, en secondes."""
    on = np.flatnonzero(audio != 0)
    jumps = np.diff(on)
    return [j / SR for j in jumps if j > 0.01 * SR]


@pytest.mark.parametrize("seed", range(5))
def test_comic_timing_whatever_the_voice_engine_adds(fart, seed):
    """Le blanc laissé par le moteur de voix ne retarde ni le pet ni la reprise."""
    audio = build(([voice(silence=0.4), PAUSE, FART, voice(silence=0.4), PAUSE], ()), seed=seed)
    before, after = gaps(audio)
    margin = 0.03  # marge gardée autour de la voix
    assert mix.BEFORE_SOUND[0] - 0.001 <= before <= mix.BEFORE_SOUND[1] + margin
    assert mix.AFTER_SOUND[0] - 0.001 <= after <= mix.AFTER_SOUND[1] + margin


def test_several_farts_are_irregular_and_never_bursts(fart):
    audio = build(([FART, FART, FART], ()))
    first, second = gaps(audio)
    assert first != second
    assert all(mix.BETWEEN_SOUNDS[0] <= g <= mix.BETWEEN_SOUNDS[1] for g in (first, second))
    assert [c["extra"] for c in fart] == [0, 0, 0]
    fart.clear()
    build(([FART], ()))
    assert fart[0]["extra"] > 0  # seul : il peut être doublé


def test_fart_as_loud_as_the_voice(fart):
    for level in (0.15, 0.3):
        build(([voice(level), PAUSE], ("angry",)), ([FART], ()))
        assert fart[-1]["target"] == pytest.approx(sounds.loudness(voice(level), SR), abs=0.5)
    build(([voice(0.001), PAUSE, FART], ()))
    assert fart[-1]["target"] == mix.SPEECH_RANGE[0]  # voix presque muette : le pet s'entend quand même
    build(([FART, voice(0.15)], ()))  # rien avant : la phrase d'après sert de repère
    assert fart[-1]["target"] == pytest.approx(sounds.loudness(voice(0.15), SR), abs=0.5)
    build(([FART], ()))
    assert fart[-1]["target"] == sounds.DEFAULT_LOUDNESS


def test_speed_setting_is_for_the_voice_only(fart):
    seen = []

    def stretch(audio, speed):
        seen.append((bool(audio.max() > 0.7), speed))
        return audio

    build(([voice(), PAUSE, FART], ()), speed=1.5, stretch=stretch)
    assert seen == [(False, 1.5), (True, 1.0)]


def test_message_without_sound_is_untouched():
    """Sans bruitage, la voix et les pauses du moteur ne changent pas."""
    a, b = voice(silence=0.1), voice(0.2)
    assert np.array_equal(build(([a, PAUSE, b, PAUSE], ())), np.concatenate([a, PAUSE, b, PAUSE]))


def test_effect_covers_voice_and_fart_in_one_go(fart, monkeypatch):
    seen = []
    monkeypatch.setattr(mix.styles_mod, "apply_effects",
                        lambda audio, sr, keys: seen.append((keys, audio.size)) or audio)
    audio = build(([voice(), PAUSE, FART], ("echo",)))
    assert seen == [(("echo",), audio.size)]


def test_no_jump_at_transitions():
    """Vrais pets : aucun saut du signal là où l'on passe de la voix au pet et inversement."""
    for seed in range(5):
        audio = build(([voice(), PAUSE, FART, voice(), PAUSE], ()), seed=seed)
        edges = np.flatnonzero(np.diff((audio != 0).astype(int)))
        assert np.abs(np.diff(audio))[edges].max() < 0.02


def _old_levels(parts, sr):
    """_levels d'avant la 0.4.2 : toutes les phrases mesurées."""
    voice = [sounds.loudness(p, sr) if mix.is_voice(p) else None for p in parts]
    levels = []
    for i, part in enumerate(parts):
        if isinstance(part, mix.Sound):
            near = [v for v in voice[:i][::-1] + voice[i + 1:] if v is not None]
            levels.append(float(np.clip(near[0], *mix.SPEECH_RANGE)) if near else sounds.DEFAULT_LOUDNESS)
    return levels


def test_loudness_only_measured_next_to_a_sound(monkeypatch):
    rng = np.random.default_rng(3)
    say = lambda gain: (gain * rng.standard_normal(SR // 2)).astype(np.float32)  # noqa: E731
    silence = np.zeros(SR // 10, dtype=np.float32)
    cases = [
        [say(0.1), silence, say(0.3), silence],
        [mix.Sound("fart"), say(0.05), silence, say(0.4)],
        [say(0.2), silence, say(0.01), mix.Sound("burp"), say(0.5), mix.Sound("fart"), mix.Sound("fart")],
        [mix.Sound("fart")],
    ]
    for parts in cases:
        assert mix._levels(parts, SR) == _old_levels(parts, SR)
    calls = []
    real = sounds.loudness
    monkeypatch.setattr(sounds, "loudness", lambda a, sr: calls.append(1) or real(a, sr))
    mix.assemble([(cases[0], ())], 1.0, SR, lambda a, s: a)
    assert calls == []  # sans bruitage, rien à mesurer
    mix._levels(cases[2], SR)
    assert len(calls) == 2  # les deux phrases voisines d'un bruitage, une fois chacune
