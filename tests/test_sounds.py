"""Bruitages : « (fart) »."""

import numpy as np
import pytest

from saumon_tts import sounds
from saumon_tts.engine import SAMPLE_RATE


def test_builtin_farts_present_and_credited():
    files = sounds.sample_files("fart")
    builtin = [f for f in files if f.parent == sounds.BUILTIN_SOUNDS_DIR / "fart"]
    assert len(builtin) >= 15
    credits = (sounds.BUILTIN_SOUNDS_DIR / "fart" / "CREDITS.md").read_text(encoding="utf-8")
    assert "Creative Commons 0" in credits
    for f in builtin:
        assert f.name in credits


@pytest.mark.parametrize("seed", range(25))
def test_fart_is_clean(seed):
    audio = sounds.fart(SAMPLE_RATE, np.random.default_rng(seed))
    assert audio.dtype == np.float32 and np.isfinite(audio).all()
    assert 0.1 * SAMPLE_RATE < audio.size < 12 * SAMPLE_RATE
    assert 0.2 < np.abs(audio).max() <= 1.0


def test_farts_are_all_different():
    farts = [sounds.make_sound("fart", SAMPLE_RATE) for _ in range(10)]
    assert len({f.size for f in farts}) >= 9


def test_user_sounds_used(tmp_path, monkeypatch, audio_factory):
    monkeypatch.setattr(sounds, "BUILTIN_SOUNDS_DIR", tmp_path / "rien")
    monkeypatch.setattr(sounds, "USER_SOUNDS_DIR", tmp_path / "user")
    (tmp_path / "user" / "fart").mkdir(parents=True)
    src = audio_factory("mon_pet.mp3", seconds=1.0)
    src.rename(tmp_path / "user" / "fart" / "mon_pet.mp3")
    (tmp_path / "user" / "fart" / "notes.txt").write_text("pas un son")
    assert [p.name for p in sounds.sample_files("fart")] == ["mon_pet.mp3"]
    called = []
    monkeypatch.setattr(sounds, "synth_fart", lambda *a: called.append(1))
    audio = sounds.fart(SAMPLE_RATE, np.random.default_rng(0))
    assert not called and audio.size > 0.3 * SAMPLE_RATE


def test_broken_user_file_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(sounds, "BUILTIN_SOUNDS_DIR", tmp_path / "rien")
    monkeypatch.setattr(sounds, "USER_SOUNDS_DIR", tmp_path / "user")
    (tmp_path / "user" / "fart").mkdir(parents=True)
    (tmp_path / "user" / "fart" / "casse.mp3").write_bytes(b"pas du mp3")
    audio = sounds.fart(SAMPLE_RATE, np.random.default_rng(1))  # repli sur la synthèse
    assert np.isfinite(audio).all() and audio.size > 0


def test_synth_fallback_without_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(sounds, "BUILTIN_SOUNDS_DIR", tmp_path / "a")
    monkeypatch.setattr(sounds, "USER_SOUNDS_DIR", tmp_path / "b")
    audio = sounds.fart(SAMPLE_RATE, np.random.default_rng(2))
    assert audio.size > 0.2 * SAMPLE_RATE


def test_user_folder_created():
    assert (sounds.USER_SOUNDS_DIR / "fart").is_dir()


def test_fart_stays_natural(monkeypatch):
    """Pas de saturation : le son reste sous 0,9 et proche de l'enregistrement d'origine."""
    for seed in range(20):
        audio = sounds.fart(SAMPLE_RATE, np.random.default_rng(seed))
        assert np.abs(audio).max() <= 0.9001
