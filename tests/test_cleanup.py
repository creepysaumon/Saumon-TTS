"""Nettoyage des extraits (séparateur simulé) : voix, originaux, caches, voix existantes."""

import json

import numpy as np
import pytest
import soundfile as sf

from saumon_tts.cleanup import Cleaner, keep_voice


def music_level(path):
    """Part du son au-dessus de 1 kHz (la « musique » des extraits de test)."""
    audio, sr = sf.read(str(path))
    spec = np.abs(np.fft.rfft(audio)) ** 2
    return float(spec[np.fft.rfftfreq(audio.size, 1 / sr) > 1000].sum() / spec.sum())


def make_old(voice):
    """meta.json d'avant la 0.3.2 : sans « cleaned »."""
    data = json.loads((voice.folder / "meta.json").read_text(encoding="utf-8"))
    data.pop("cleaned", None)
    (voice.folder / "meta.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def cleaner():
    return Cleaner("cpu")


# --------------------------------------------------------------------------- décision
def test_keep_voice_decisions():
    rng = np.random.default_rng(0)
    voice = rng.normal(0, 0.1, 24000).astype(np.float32)
    noise = rng.normal(0, 0.1, 24000).astype(np.float32)
    kept, db = keep_voice(voice + 0.3 * noise, voice)
    assert kept is not None and -12 < db < -9
    assert keep_voice(voice + 0.01 * noise, voice)[0] is None   # déjà propre : on n'y touche pas
    assert keep_voice(voice + noise, 0.05 * voice)[0] is None   # voix presque effacée : erreur
    assert keep_voice(voice, np.full(24000, np.nan, np.float32))[0] is None
    assert keep_voice(voice + noise, voice[:-10])[0].size == voice.size


def test_gpu_failure_falls_back_to_cpu(noisy_audio, tmp_path, fake_separator, monkeypatch):
    c = Cleaner()
    monkeypatch.setattr(c, "_pick_device", lambda: "cuda")
    fake_separator.broken = {"cuda"}
    assert c(noisy_audio(), tmp_path / "o.wav").changed
    assert fake_separator.made == ["cuda", "cpu"]
    c.release()
    c.release()


def test_silence_is_left_alone(tmp_path, cleaner):
    sf.write(str(tmp_path / "s.wav"), np.zeros(24000), 24000)
    assert not cleaner(tmp_path / "s.wav", tmp_path / "o.wav").changed
    assert not (tmp_path / "o.wav").exists()


# --------------------------------------------------------------------------- création
def test_create_cleans_and_keeps_originals(library, noisy_audio, cleaner):
    v = library.create("Saumon", [str(noisy_audio())], "fr", consent=True, cleaner=cleaner)
    assert music_level(v.sample_paths[0]) < 0.001
    assert music_level(v.folder / "originaux" / "sample_01.wav") > 0.1
    assert v.cleaned is True and library.get("Saumon").cleaned is True
    assert library.to_clean() == []
    assert not list(library.root.glob("*.tmp"))


def test_clean_sample_is_not_modified(library, audio_factory, cleaner):
    a = library.create("A", [str(audio_factory())], "fr", consent=True)
    b = library.create("B", [str(audio_factory())], "fr", consent=True, cleaner=cleaner)
    assert (a.folder / "sample_01.wav").read_bytes() == (b.folder / "sample_01.wav").read_bytes()
    assert b.cleaned is True and not b.has_originals()


def test_unchecked_box_is_respected(library, noisy_audio):
    v = library.create("Saumon", [str(noisy_audio())], "fr", consent=True)
    assert v.cleaned is False and music_level(v.sample_paths[0]) > 0.1
    assert library.to_clean() == []  # jamais nettoyée dans le dos de l'utilisateur


def test_create_survives_a_cleaning_failure(library, noisy_audio, cleaner, fake_separator):
    fake_separator.broken = {"cpu"}
    v = library.create("Saumon", [str(noisy_audio())], "fr", consent=True, cleaner=cleaner)
    assert music_level(v.sample_paths[0]) > 0.1
    assert library.to_clean() == ["Saumon"]  # nouvel essai au prochain lancement


# --------------------------------------------------------------------------- voix existantes
@pytest.mark.parametrize("engine_name", ["classique", "expressif"])
def test_old_voice_cleaned_once(library, noisy_audio, cleaner, engine, fake_separator, engine_name):
    v = library.create("Saumon", [str(noisy_audio()), str(noisy_audio("b.wav"))], "fr", consent=True,
                       engine=engine_name)
    library.set_style_samples("Saumon", "angry", [str(noisy_audio("colere.wav", seconds=3))])
    make_old(v)
    engine.synthesize("(angry) salut (normal) ça va", v)
    cache = v.latents_path if v.is_classic else v.cond_path
    assert cache.exists()
    before = {rel: (v.folder / rel).read_bytes() for rel in v.all_samples()}
    assert len(before) == 3 and library.to_clean() == ["Saumon"]

    done = library.clean("Saumon", cleaner, engine.lock)
    assert done.cleaned is True and done.engine == engine_name
    assert not cache.exists() and not list(v.folder.glob("styles/*/latents.pt"))
    for rel, data in before.items():
        assert music_level(v.folder / rel) < 0.001
        assert (v.folder / "originaux" / rel).read_bytes() == data
    assert library.to_clean() == []
    assert done.styles_with_samples() == ["angry"]
    engine.forget_voice(done)
    engine.synthesize("salut", done)
    assert cache.exists()  # réanalysée


def test_cleaning_again_starts_from_the_originals(library, noisy_audio, cleaner):
    v = library.create("Saumon", [str(noisy_audio())], "fr", consent=True, cleaner=cleaner)
    original = (v.folder / "originaux" / "sample_01.wav").read_bytes()
    once = (v.folder / "sample_01.wav").read_bytes()
    library.clean("Saumon", cleaner)
    assert (v.folder / "originaux" / "sample_01.wav").read_bytes() == original
    assert (v.folder / "sample_01.wav").read_bytes() == once


def test_failure_changes_nothing(library, noisy_audio, cleaner, fake_separator):
    v = library.create("Saumon", [str(noisy_audio()), str(noisy_audio("b.wav"))], "fr", consent=True)
    make_old(v)
    files = {p: p.read_bytes() for p in v.folder.rglob("*") if p.is_file()}
    fake_separator.broken = {"cpu"}
    with pytest.raises(RuntimeError):
        library.clean("Saumon", cleaner)
    assert files == {p: p.read_bytes() for p in v.folder.rglob("*") if p.is_file()}
    assert library.to_clean() == ["Saumon"] and not list(library.root.glob("*.tmp"))


def test_restore_originals(library, noisy_audio, cleaner, engine):
    v = library.create("Saumon", [str(noisy_audio())], "fr", consent=True, cleaner=cleaner)
    original = (v.folder / "originaux" / "sample_01.wav").read_bytes()
    engine.synthesize("salut", v)
    back = library.restore("Saumon", engine.lock)
    assert (v.folder / "sample_01.wav").read_bytes() == original
    assert back.cleaned is False and not back.has_originals() and library.to_clean() == []
    assert not v.latents_path.exists()


# --------------------------------------------------------------------------- pendant le nettoyage
def test_voice_deleted_while_cleaning(library, noisy_audio, cleaner):
    v = library.create("Saumon", [str(noisy_audio())], "fr", consent=True)

    def slow(src, dst):
        result = cleaner(src, dst)
        library.delete("Saumon")
        return result

    assert library.clean("Saumon", slow) is None
    assert not v.folder.exists() and list(library.root.iterdir()) == []


def test_emotion_replaced_while_cleaning(library, noisy_audio, cleaner):
    library.create("Saumon", [str(noisy_audio())], "fr", consent=True)
    library.set_style_samples("Saumon", "sad", [str(noisy_audio("x.wav", seconds=3))])
    new = noisy_audio("y.wav", seconds=4)

    def slow(src, dst):
        result = cleaner(src, dst)
        if "styles" in str(src):
            library.set_style_samples("Saumon", "sad", [str(new)])
        return result

    v = library.clean("Saumon", slow)
    assert sf.info(v.style_samples("sad")[0]).duration == pytest.approx(4, abs=0.1)  # le nouvel extrait reste


def test_delete_removes_originals(library, noisy_audio, cleaner):
    v = library.create("Saumon", [str(noisy_audio())], "fr", consent=True, cleaner=cleaner)
    library.delete("Saumon")
    assert not v.folder.exists() and list(library.root.iterdir()) == []


# --------------------------------------------------------------------------- émotions
def test_emotion_sample_cleaned(library, noisy_audio, audio_factory, cleaner):
    v = library.create("Saumon", [str(audio_factory())], "fr", consent=True, cleaner=cleaner)
    kept = v.folder / "originaux" / "styles" / "angry"
    library.set_style_samples("Saumon", "angry", [str(noisy_audio(seconds=3))], cleaner=cleaner)
    assert music_level(v.style_samples("angry")[0]) < 0.001
    assert music_level(kept / "sample_01.wav") > 0.1
    assert [p.name for p in v.style_dir("angry").iterdir()] == ["sample_01.wav"]
    # nouvel extrait déjà propre : l'ancien original ne doit pas rester
    library.set_style_samples("Saumon", "angry", [str(audio_factory("p.wav", seconds=3))], cleaner=cleaner)
    assert not kept.exists()
    library.set_style_samples("Saumon", "angry", [str(noisy_audio(seconds=3))], cleaner=cleaner)
    library.remove_style_samples("Saumon", "angry")
    assert not kept.exists() and v.styles_with_samples() == []


# --------------------------------------------------------------------------- vrai module, faux modèle
@pytest.fixture
def separator_module(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    import saumon_tts

    spec = importlib.util.spec_from_file_location(
        "saumon_tts._vrai_separator", Path(saumon_tts.__file__).with_name("separator.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "MODEL_PATH", tmp_path / "hdemucs" / "modele.pt")
    return module


def test_chunks_are_joined_without_seams(separator_module):
    import torch

    sep = separator_module.Separator.__new__(separator_module.Separator)
    sep.device = "cpu"
    sep.model = lambda x: torch.stack([x * 0, x * 0, x * 0, x], dim=1)  # tout est « voix »
    t = np.arange(24000 * 21) / 24000
    audio = (0.05 + 0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    voice = sep.voice(audio, 24000)
    assert voice.size == audio.size
    assert np.abs(voice - (audio - audio.mean()))[200:-200].max() < 0.01


def test_model_download_is_verified(separator_module, monkeypatch):
    import hashlib
    import io

    from saumon_tts import download

    monkeypatch.setattr(separator_module, "MODEL_SIZE", 6)
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"modele"))
    with pytest.raises(RuntimeError, match="incomplet"):
        separator_module.ensure_model_downloaded()
    assert list(separator_module.MODEL_PATH.parent.iterdir()) == []
    monkeypatch.setattr(separator_module, "MODEL_SHA256", hashlib.sha256(b"modele").hexdigest())
    assert separator_module.ensure_model_downloaded().read_bytes() == b"modele"
    monkeypatch.setattr(download.urllib.request, "urlopen", None)
    separator_module.ensure_model_downloaded()  # déjà là : aucun accès au réseau
