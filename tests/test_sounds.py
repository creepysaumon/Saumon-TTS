"""Bruitages : les pets, et ce que tous les bruitages ont en commun."""

from dataclasses import replace

import numpy as np
import pytest

from saumon_tts import sounds
from saumon_tts.engine import SAMPLE_RATE


def set_kind(monkeypatch, name, **changes):
    monkeypatch.setitem(sounds.KINDS, name, replace(sounds.KINDS[name], **changes))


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
    set_kind(monkeypatch, "fart", fallback=lambda *a: called.append(1))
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


# --------------------------------------------------------------------------- diversité
# Tirages à graine fixe et mémoire neuve : le résultat est toujours le même, jamais au hasard.
def draw(n, monkeypatch, double=0.0, triple=0.0, name="fart"):
    """n bruitages à la suite, avec les enregistrements choisis."""
    set_kind(monkeypatch, name, double=double, triple=triple)
    memory, rng, picked = sounds.Memory(), np.random.default_rng(1234), []
    real = memory.pick

    def pick(*args, **kwargs):
        picked.append(real(*args, **kwargs))
        return picked[-1]

    memory.pick = pick
    return [sounds.play(name, SAMPLE_RATE, rng, memory=memory) for _ in range(n)], picked


def spectrum(audio):
    """Empreinte du timbre : énergie par bande de fréquences, sans tenir compte du volume."""
    power = np.abs(np.fft.rfft(audio, 1 << 18)) ** 2
    edges = np.geomspace(40, 11000, 17) / SAMPLE_RATE * (1 << 18)
    bands = np.array([power[int(a):int(b)].sum() for a, b in zip(edges, edges[1:])])
    return 10 * np.log10(bands / bands.sum() + 1e-6)


@pytest.mark.parametrize("name", list(sounds.KINDS))
def test_no_close_repeat(monkeypatch, name):
    _, picked = draw(400, monkeypatch, name=name)
    names = [s.path.name for s in picked]
    files = sounds.sample_files(name)
    assert set(names) == {f.name for f in files}  # tous servent
    away = len(files) * 3 // 5
    assert all(len(set(names[i:i + away])) == away for i in range(len(names) - away))
    counts = [names.count(f.name) for f in files]
    assert max(counts) <= 2 * min(counts)  # et à peu près autant les uns que les autres


def test_consecutive_farts_sound_different(monkeypatch):
    """Le contenu change, pas seulement la durée : écart de timbre moyen par bande, en dB."""
    audios, _ = draw(60, monkeypatch)
    prints = [spectrum(a) for a in audios]
    gaps = [np.abs(a - b).mean() for a, b in zip(prints, prints[1:])]
    assert min(gaps) > 1.0 and np.median(gaps) > 4.0


def test_same_recording_never_twice_identical():
    sample = sounds._load(sounds.sample_files("fart")[0], SAMPLE_RATE)
    rng = np.random.default_rng(5)
    a, b = (sounds._variant(sample, SAMPLE_RATE, rng, float(rng.uniform(0.94, 1.06))) for _ in range(2))
    assert a.size != b.size
    assert abs(a.size / sample.audio.size - 1) < 0.5  # mais reconnaissable


@pytest.mark.parametrize("name", list(sounds.KINDS))
def test_same_seed_same_sound(name):
    a, b = (sounds.play(name, SAMPLE_RATE, np.random.default_rng(7), memory=sounds.Memory()) for _ in range(2))
    assert np.array_equal(a, b)


def test_double_and_triple(monkeypatch):
    for chances, total in (({"double": 1.0}, 2), ({"triple": 1.0}, 3)):
        audios, picked = draw(12, monkeypatch, **chances)
        longest = sounds.MAX_BURST_SECONDS * SAMPLE_RATE
        assert 12 < len(picked) <= 12 * total
        assert all(a.size <= max(longest, sounds.MAX_SAMPLE_SECONDS * SAMPLE_RATE) for a in audios)
    sounds_only_one = sounds.Memory()
    calls = []
    real = sounds_only_one.pick
    sounds_only_one.pick = lambda *a, **k: calls.append(1) or real(*a, **k)
    sounds.fart(SAMPLE_RATE, np.random.default_rng(0), memory=sounds_only_one, extra=0)
    assert calls == [1]  # plus de place dans le message : pas de rafale


@pytest.mark.parametrize("name", list(sounds.KINDS))
def test_series_rhythm_is_never_regular(monkeypatch, name):
    """Les deux silences d'un triple diffèrent toujours nettement, dans les bornes du bruitage."""
    set_kind(monkeypatch, name, double=0.0, triple=1.0)
    monkeypatch.setattr(sounds, "_variant", lambda s, sr, rng, f: np.full(2400, 0.5, np.float32))
    _, shortest, longest = sounds.KINDS[name].gap
    triples = 0
    for seed in range(60):
        audio = sounds.play(name, SAMPLE_RATE, np.random.default_rng(seed), memory=sounds.Memory())
        edges = np.flatnonzero(np.diff((audio == 0).astype(int)))
        gaps = (edges[1::2] - edges[::2]) / SAMPLE_RATE
        if len(gaps) == 2:
            triples += 1
            assert abs(gaps[1] - gaps[0]) > 0.199 * gaps[0]
            assert shortest - 0.001 <= gaps.min() and gaps.max() <= longest + 0.001
    assert triples > 20


@pytest.mark.parametrize("name", list(sounds.KINDS))
def test_every_kind_is_complete(name):
    """Balises, dossier du streamer et secours : rien à câbler à la main pour un nouveau bruitage."""
    kind = sounds.KINDS[name]
    assert name in kind.aliases and all(sounds.SOUND_ALIASES[a] == name for a in kind.aliases)
    assert (sounds.USER_SOUNDS_DIR / name).is_dir() and name in sounds.GENERATORS
    assert kind.fallback(SAMPLE_RATE, np.random.default_rng(0)).size > 0


def test_burst_stays_in_character():
    """La suite d'une rafale vient de la même prise, ou d'un timbre voisin."""
    def sample(name, brightness):
        return sounds.Sample(sounds.Path(name), np.ones(10, np.float32), 0.5, brightness)

    library = [sample("freesound_1_1.ogg", 8.0), sample("freesound_1_2.ogg", 12.0)]
    library += [sample(f"autre{i}.ogg", 8.0 + i / 2) for i in range(8)]
    for seed in range(10):
        follow = sounds.Memory().pick(library, np.random.default_rng(seed), like=library[0])
        assert follow.path.name in ("freesound_1_2.ogg", "autre0.ogg", "autre1.ogg")


# --------------------------------------------------------------------------- qualité du signal
def test_loudness_reference():
    """Valeur de référence de l'UIT-R BS.1770 : un son pur de 997 Hz à fond fait -3,01 LUFS."""
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    assert abs(sounds.loudness(np.sin(2 * np.pi * 997 * t), SAMPLE_RATE) + 3.01) < 0.05


def test_volume_follows_target(monkeypatch):
    set_kind(monkeypatch, "fart", double=0.0, triple=0.0)
    for seed in range(20):
        audio = sounds.fart(SAMPLE_RATE, np.random.default_rng(seed), target=-20.0, memory=sounds.Memory())
        level = sounds.loudness(audio, SAMPLE_RATE)
        assert level < -18.4  # jamais plus fort que demandé
        assert level > -21.6 or np.abs(audio).max() > 0.89  # moins fort seulement pour ne pas écrêter


def test_no_click_at_the_edges():
    for seed in range(20):
        audio = sounds.fart(SAMPLE_RATE, np.random.default_rng(seed), memory=sounds.Memory())
        assert abs(audio[0]) < 1e-4 and abs(audio[-1]) < 1e-4


def test_varispeed_adds_no_artifact():
    """Un son pur reste pur, juste plus aigu."""
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    out = sounds._varispeed(np.sin(2 * np.pi * 2000 * t).astype(np.float32), 1.05)
    power = np.abs(np.fft.rfft(out * np.hanning(out.size))) ** 2
    freqs = np.fft.rfftfreq(out.size, 1 / SAMPLE_RATE)
    tone = np.abs(freqs - 2100) < 20
    assert power[~tone].sum() < 1e-6 * power[tone].sum()


def test_trim_keeps_the_sound():
    sr = SAMPLE_RATE
    burst = 0.5 * np.sin(2 * np.pi * 100 * np.arange(sr // 2) / sr).astype(np.float32)
    silence = np.zeros(sr, np.float32)
    out = sounds.trim(np.concatenate([silence, burst, silence]), sr)
    assert burst.size <= out.size < burst.size + 0.04 * sr
    assert np.abs(out).max() == np.abs(burst).max()
