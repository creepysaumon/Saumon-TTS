"""Moteur TTS avec un modèle XTTS simulé."""

import numpy as np
import pytest

from saumon_tts import engine as engine_mod
from saumon_tts.engine import SAMPLE_RATE, split_text


# --------------------------------------------------------------------------- découpage
def test_split_short_text():
    assert split_text("Salut le chat !") == ["Salut le chat !"]


def test_split_empty():
    assert split_text("") == [] and split_text("   ") == []


def test_split_groups_sentences_under_limit():
    text = "Phrase un. Phrase deux! Phrase trois? Phrase quatre…"
    assert split_text(text, limit=25) == ["Phrase un. Phrase deux!", "Phrase trois?", "Phrase quatre…"]


def test_split_keeps_order_and_content():
    text = "Bonjour. " * 40 + "x" * 500 + " fin."
    chunks = split_text(text, limit=220)
    assert all(0 < len(c) <= 220 for c in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_split_long_sentence_on_spaces():
    chunks = split_text("mot " * 100, limit=50)
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks).split() == ["mot"] * 100


# --------------------------------------------------------------------------- synthèse
def test_synthesize(engine, fake_model, voice):
    audio = engine.synthesize("Bonjour tout le monde", voice, speed=1.2, temperature=0.5)
    assert audio.dtype == np.float32 and audio.ndim == 1
    call = fake_model.inference_calls[0]
    assert call["text"] == "Bonjour tout le monde"
    assert call["language"] == "fr"
    assert call["speed"] == 1.2 and call["temperature"] == 0.5
    assert call["enable_text_splitting"] is False
    # signal + 0,15 s de silence
    assert len(audio) == int(SAMPLE_RATE * 0.2) + int(SAMPLE_RATE * 0.15)


def test_synthesize_long_text_in_chunks(engine, fake_model, voice):
    engine.synthesize("Une phrase. " * 60, voice)
    assert len(fake_model.inference_calls) > 1
    assert all(len(c["text"]) <= 220 for c in fake_model.inference_calls)


def test_synthesize_accepts_torch_output(engine, fake_model, voice):
    import torch

    fake_model.inference = lambda *a, **k: {"wav": torch.ones(100)}
    assert engine.synthesize("x", voice).dtype == np.float32


def test_latents_cached_in_memory_and_on_disk(engine, fake_model, voice):
    engine.synthesize("un", voice)
    engine.synthesize("deux", voice)
    assert len(fake_model.latent_calls) == 1
    assert fake_model.latent_calls[0] == voice.sample_paths
    assert voice.latents_path.exists()

    # nouveau moteur (redémarrage de l'appli) : relu depuis le disque
    from saumon_tts.engine import TTSEngine

    other_model = type(fake_model)()
    eng2 = TTSEngine("cpu")
    eng2._model, eng2.device = other_model, "cpu"
    eng2.synthesize("trois", voice)
    assert other_model.latent_calls == []


def test_latents_recomputed_when_samples_change(engine, fake_model, voice):
    engine.prepare_voice(voice)
    engine.forget_voice(voice)
    voice.samples = voice.samples + ["sample_99.wav"]
    engine.prepare_voice(voice)
    assert len(fake_model.latent_calls) == 2


def test_corrupted_latents_cache(engine, fake_model, voice):
    voice.latents_path.write_bytes(b"pas un fichier torch")
    engine.synthesize("x", voice)
    assert len(fake_model.latent_calls) == 1


def test_model_error_propagates(engine, voice):
    engine._model.fail_on = "boom"
    with pytest.raises(RuntimeError):
        engine.synthesize("boom", voice)


def test_load_is_noop_when_loaded(engine):
    assert engine.loaded and engine.load() == "cpu"


# --------------------------------------------------------------------------- téléchargement
def _fake_snapshot(succeed_on, calls, tmp_dir):
    def snapshot_download(repo, local_dir, token, ignore_patterns):
        calls.append({"repo": repo, "token": token, "local_dir": local_dir, "ignore": ignore_patterns})
        if repo != succeed_on:
            raise RuntimeError(f"401 {repo}")
        for f in ("config.json", "model.pth", "vocab.json"):
            (tmp_dir / f).write_text("x")
        return str(tmp_dir)
    return snapshot_download


def test_download_never_sends_a_token(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot("coqui/XTTS-v2", calls, tmp_path))
    assert engine_mod.ensure_model_downloaded() == tmp_path
    assert calls[0]["token"] is False
    assert "samples/*" in calls[0]["ignore"]


def test_download_falls_back_to_second_repo(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot("tts-hub/XTTS-v2", calls, tmp_path))
    engine_mod.ensure_model_downloaded()
    assert [c["repo"] for c in calls] == ["coqui/XTTS-v2", "tts-hub/XTTS-v2"]


def test_download_all_fail(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot("aucun", [], tmp_path))
    with pytest.raises(RuntimeError, match="impossible"):
        engine_mod.ensure_model_downloaded()


def test_download_skipped_when_present(tmp_path, monkeypatch):
    import huggingface_hub

    for f in ("config.json", "model.pth", "vocab.json"):
        (tmp_path / f).write_text("x")
    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("téléchargé"))
    assert engine_mod.ensure_model_downloaded() == tmp_path


# --------------------------------------------------------------------------- repli GPU -> processeur
def _on_gpu(engine, fake_model, device="xpu"):
    engine.device, engine.device_label = device, "GPU Intel (XPU)"
    fake_model.to(device)
    changes = []
    engine.on_device_change = changes.append
    return changes


def test_gpu_failure_falls_back_to_cpu(engine, fake_model, voice):
    changes = _on_gpu(engine, fake_model)
    fake_model.broken_devices = {"xpu"}
    audio = engine.synthesize("Bonjour", voice)
    assert len(audio) > 0
    assert engine.device == "cpu" and fake_model.device == "cpu"
    assert engine.device_label == "Processeur (lent)"
    assert changes == ["Processeur (lent)"]
    # la suite reste sur le processeur, sans nouveau changement
    engine.synthesize("Encore", voice)
    assert changes == ["Processeur (lent)"]


def test_gpu_works_no_fallback(engine, fake_model, voice):
    changes = _on_gpu(engine, fake_model, "mps")
    engine.synthesize("Bonjour", voice)
    assert engine.device == "mps" and changes == []


def test_latents_moved_to_cpu_on_fallback(engine, fake_model, voice):
    _on_gpu(engine, fake_model)
    engine.prepare_voice(voice)
    fake_model.broken_devices = {"xpu"}
    engine.synthesize("Bonjour", voice)
    gpt, spk = engine._latents[str(voice.folder)]
    assert gpt.device.type == "cpu" and spk.device.type == "cpu"


def test_error_on_cpu_is_raised(engine, fake_model, voice):
    fake_model.fail_on = "boum"
    with pytest.raises(RuntimeError):
        engine.synthesize("boum", voice)


def test_error_on_both_gpu_and_cpu_is_raised(engine, fake_model, voice):
    _on_gpu(engine, fake_model)
    fake_model.fail_on = "boum"
    with pytest.raises(RuntimeError):
        engine.synthesize("boum", voice)
    assert engine.device == "cpu"


# --------------------------------------------------------------------------- variations
def test_synthesize_with_style_changes_params_and_text(engine, fake_model, voice):
    engine.synthesize("Tu as perdu.", voice, speed=1.0, temperature=0.7, styles=["angry"])
    call = fake_model.inference_calls[0]
    assert call["text"] == "Tu as perdu !"
    assert call["speed"] > 1.0 and call["temperature"] > 0.7


def test_synthesize_with_effect(engine, fake_model, voice):
    plain = engine.synthesize("Bonjour tout le monde", voice)
    echo = engine.synthesize("Bonjour tout le monde", voice, styles=["echo"])
    assert echo.size > plain.size and echo.dtype == np.float32


def test_emotion_sample_used_for_tone(engine, fake_model, voice, library, audio_factory):
    library.set_style_samples(voice.name, "angry", [str(audio_factory("colere.wav", seconds=4))])
    voice = library.get(voice.name)
    engine.synthesize("Grr", voice, styles=["angry"])
    assert any("styles" in p for paths in fake_model.latent_calls for p in paths)
    assert (voice.style_dir("angry") / "latents.pt").exists()
    n = len(fake_model.latent_calls)
    engine.synthesize("Encore", voice, styles=["angry"])
    assert len(fake_model.latent_calls) == n  # en cache
    engine.forget_voice(voice)
    assert not engine._latents


def test_no_emotion_sample_no_extra_latents(engine, fake_model, voice):
    engine.synthesize("Grr", voice, styles=["angry", "robot"])
    assert len(fake_model.latent_calls) == 1


def test_fart_inserted_between_words(engine, fake_model, voice):
    audio = engine.synthesize("pardon (fart) c'était pas moi", voice)
    assert [c["text"] for c in fake_model.inference_calls] == ["pardon", "c'était pas moi"]
    assert audio.size > 0.3 * SAMPLE_RATE


def test_fart_alone_needs_no_speech(engine, fake_model, voice):
    a = engine.synthesize("(fart)", voice)
    b = engine.synthesize("(fart)", voice)
    assert fake_model.inference_calls == []
    assert a.size != b.size  # jamais deux pareils


def test_fart_with_effect_and_emotion(engine, fake_model, voice):
    audio = engine.synthesize("(fart) oups.", voice, styles=["angry", "echo"])
    assert fake_model.inference_calls[0]["text"] == "oups !"
    assert np.isfinite(audio).all()


def test_user_example_in_engine(engine, fake_model, voice):
    text = ("(fear) J'ai peur, j'ai mal au ventre, je ne sais pas ce qui m'arrive (fart) "
            "(angry) Attaque à la bombe ! (fart) (fart) (normal) cela m'a fait du bien")
    audio = engine.synthesize(text, voice, speed=1.0, temperature=0.7)
    calls = fake_model.inference_calls
    assert [c["text"] for c in calls] == [
        "J... J'ai peur... j'ai mal au ventre... je ne sais pas ce qui m'arrive...",
        "Attaque à la bombe !",
        "cela m'a fait du bien",
    ]
    assert calls[0]["speed"] > 1.0 and calls[1]["temperature"] > 0.7
    assert calls[2]["speed"] == 1.0 and calls[2]["temperature"] == 0.7
    assert audio.dtype == np.float32 and np.isfinite(audio).all()


def test_voice_and_language_switch(engine, fake_model, voice, library, audio_factory):
    bob = library.create("Bob", [str(audio_factory("bob.wav"))], "fr", consent=True)
    text = "(angry) salut (vox:Bob) (lang:en) hello (vox:Inconnue) toujours"
    engine.synthesize(text, voice, get_voice=library.get)
    calls = [(c["text"], c["language"]) for c in fake_model.inference_calls]
    assert calls == [("salut !", "fr"), ("hello !", "en"), ("toujours !", "en")]
    assert len(fake_model.latent_calls) == 2  # Saumon et Bob, une seule fois chacune
    engine.synthesize("(vox:Bob) encore", voice, get_voice=library.get)
    assert len(fake_model.latent_calls) == 2  # en cache
    assert bob.latents_path.exists()


def test_voice_switch_without_resolver_keeps_voice(engine, fake_model, voice):
    engine.synthesize("(vox:Bob) salut", voice)
    assert fake_model.inference_calls[0]["language"] == "fr"


def test_emotions_not_applied_to_farts(engine, fake_model, voice, monkeypatch):
    from saumon_tts import styles as styles_mod

    seen = []
    real = styles_mod.apply_effects
    monkeypatch.setattr(styles_mod, "apply_effects",
                        lambda audio, sr, keys, ws=None: seen.append(tuple(keys)) or real(audio, sr, keys, ws))
    engine.synthesize("(angry) (echo) grr (fart) encore", voice)
    assert seen == [("angry", "echo"), ("echo",), ("angry", "echo")]
