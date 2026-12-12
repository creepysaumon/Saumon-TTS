"""Moteur TTS avec un modèle de voix simulé."""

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
    audio = engine.synthesize("Bonjour tout le monde", voice, temperature=0.5)
    assert audio.dtype == np.float32 and audio.ndim == 1
    call = fake_model.generate_calls[0]
    assert call["text"] == "Bonjour tout le monde"
    assert call["language"] == "fr"
    assert call["temperature"] == 0.5
    assert call["exaggeration"] == 0.5 and call["cfg_weight"] == 0.5
    assert call["prompt"] is None  # extrait-guide pris dans la voix elle-même
    # signal + 0,15 s de silence
    assert len(audio) == int(SAMPLE_RATE * 0.2) + int(SAMPLE_RATE * 0.15)


def test_expressiveness_setting(engine, fake_model, voice):
    engine.synthesize("Bonjour", voice, expressiveness=0.9)
    assert fake_model.generate_calls[0]["exaggeration"] == 0.9


def test_speed_is_time_stretch(engine, fake_model, voice):
    normal = engine.synthesize("Bonjour tout le monde, ça va bien ?", voice)
    fast = engine.synthesize("Bonjour tout le monde, ça va bien ?", voice, speed=1.5)
    assert fast.size < normal.size


def test_old_language_codes(engine, fake_model, voice):
    voice.language = "zh-cn"
    engine.synthesize("ni hao", voice)
    assert fake_model.generate_calls[0]["language"] == "zh"


def test_synthesize_long_text_in_chunks(engine, fake_model, voice):
    engine.synthesize("Une phrase. " * 60, voice)
    assert len(fake_model.generate_calls) > 1
    assert all(len(c["text"]) <= 250 for c in fake_model.generate_calls)


def test_voice_analysis_cached_in_memory_and_on_disk(engine, fake_model, voice):
    engine.synthesize("un", voice)
    engine.synthesize("deux", voice)
    assert fake_model.analyze_calls == [1]
    assert voice.cond_path.exists()

    # nouveau moteur (redémarrage de l'appli) : relu depuis le disque
    from saumon_tts.engine import TTSEngine

    other_model = type(fake_model)()
    eng2 = TTSEngine("cpu")
    eng2._model, eng2.device = other_model, "cpu"
    eng2.synthesize("trois", voice)
    assert other_model.analyze_calls == []


def test_analysis_recomputed_when_samples_change(engine, fake_model, voice):
    engine.prepare_voice(voice)
    engine.forget_voice(voice)
    voice.samples = voice.samples + ["sample_01.wav"]
    engine.prepare_voice(voice)
    assert len(fake_model.analyze_calls) == 2


def test_corrupted_cache(engine, fake_model, voice):
    voice.cond_path.write_bytes(b"pas un fichier torch")
    engine.synthesize("x", voice)
    assert len(fake_model.analyze_calls) == 1


def test_old_cache_version_recomputed(engine, fake_model, voice):
    import torch

    torch.save({"version": 1, "samples": voice.samples, "state": {}}, voice.cond_path)
    engine.synthesize("x", voice)
    assert fake_model.analyze_calls == [1]


def test_model_error_propagates(engine, voice):
    engine._model.fail_on = "boom"
    with pytest.raises(RuntimeError):
        engine.synthesize("boom", voice)


def test_load_is_noop_when_loaded(engine):
    assert engine.loaded and engine.load() == "cpu"


# --------------------------------------------------------------------------- téléchargement
def _fake_snapshot(calls, tmp_dir, fail=False, files=None):
    def snapshot_download(repo, local_dir, token, allow_patterns):
        calls.append({"repo": repo, "token": token, "local_dir": local_dir, "allow": allow_patterns})
        if fail:
            raise RuntimeError(f"401 {repo}")
        for f in files if files is not None else allow_patterns:
            (tmp_dir / f).write_text("x")
        return str(tmp_dir)
    return snapshot_download


def test_download_never_sends_a_token(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot(calls, tmp_path))
    assert engine_mod.ensure_model_downloaded() == tmp_path
    assert calls[0]["token"] is False
    assert calls[0]["repo"] == "ResembleAI/chatterbox"
    assert "t3_mtl23ls_v3.safetensors" in calls[0]["allow"]


def test_download_fails(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot([], tmp_path, fail=True))
    with pytest.raises(RuntimeError, match="impossible"):
        engine_mod.ensure_model_downloaded()


def test_download_incomplete(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot([], tmp_path, files=["ve.pt"]))
    with pytest.raises(RuntimeError, match="manquants"):
        engine_mod.ensure_model_downloaded()


def test_download_skipped_when_present(tmp_path, monkeypatch):
    import huggingface_hub

    from saumon_tts.expressive import REQUIRED_FILES

    for f in REQUIRED_FILES:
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


def test_voice_moved_to_cpu_on_fallback(engine, fake_model, voice):
    _on_gpu(engine, fake_model)
    engine.prepare_voice(voice)
    fake_model.broken_devices = {"xpu"}
    engine.synthesize("Bonjour", voice)
    cond, _ = engine._voices[str(voice.folder)]
    assert cond.device == "cpu"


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


# --------------------------------------------------------------------------- émotions
def test_emotion_is_played_by_the_model(engine, fake_model, voice, monkeypatch, tmp_path):
    """(angry) : extrait d'acteur comme guide + intensité forte, et AUCUN effet sonore."""
    from tests.conftest import make_audio

    make_audio(tmp_path / "angry_m.wav", seconds=3)
    (tmp_path / "neutral").mkdir()
    make_audio(tmp_path / "neutral" / "angry_m.wav", seconds=3)
    monkeypatch.setattr(engine_mod, "EMOTIONS_DIR", tmp_path)
    plain = engine.synthesize("Tu as perdu.", voice)
    angry = engine.synthesize("Tu as perdu.", voice, temperature=0.7, styles=["angry"])
    call = fake_model.generate_calls[-1]
    assert call["text"] == "Tu as perdu!"
    assert call["guided"] and call["prompt"] is not None  # guidage ému / neutre de l'acteur
    assert call["variant"] == "V2" and call["guidance"] == 1.5
    assert call["exaggeration"] > 0.5 and call["temperature"] == 0.7
    assert np.array_equal(plain, angry)  # même signal : pas de traitement du son


def test_emotion_asset_matches_voice_gender(engine, fake_model, voice, monkeypatch, tmp_path):
    from tests.conftest import make_audio

    (tmp_path / "neutral").mkdir()
    for g, sec in (("m", 2), ("f", 3)):
        make_audio(tmp_path / f"sad_{g}.wav", seconds=sec)
        make_audio(tmp_path / "neutral" / f"sad_{g}.wav", seconds=1)
    monkeypatch.setattr(engine_mod, "EMOTIONS_DIR", tmp_path)
    engine.synthesize("Bof", voice, styles=["sad"])  # voix grave (120 Hz) -> homme
    assert abs(fake_model.prompt_calls[0] - 2 * SAMPLE_RATE) < 50
    fake_model.pitch = 220.0  # voix aiguë -> femme
    voice2_folder = voice.folder
    engine.forget_voice(voice)
    voice.cond_path.unlink()
    engine.synthesize("Bof", voice, styles=["sad"])
    assert abs(fake_model.prompt_calls[-1] - 3 * SAMPLE_RATE) < 50 and voice2_folder.exists()


def test_emotion_asset_other_gender_fallback(tmp_path, monkeypatch):
    (tmp_path / "fear_f.ogg").write_bytes(b"x")
    monkeypatch.setattr(engine_mod, "EMOTIONS_DIR", tmp_path)
    assert engine_mod.bundled_emotion_file("fear", "m").name == "fear_f.ogg"
    assert engine_mod.bundled_emotion_file("nope", "m") is None


def test_bundled_emotions_exist():
    """Chaque émotion a un extrait d'acteur pour les voix d'homme et de femme."""
    from saumon_tts import styles

    for s in styles.STYLES.values():
        if s.emotion:
            for g in ("m", "f"):
                p = engine_mod.bundled_emotion_file(s.prompt, g)
                assert p is not None and p.stem == f"{s.prompt}_{g}", (s.key, g)
                n = engine_mod.bundled_emotion_file(s.prompt, g, "neutral")
                assert n is not None and n.stem == f"{s.prompt}_{g}", (s.key, g)


def test_emotion_without_any_guide_still_uses_intensity(engine, fake_model, voice, monkeypatch, tmp_path):
    monkeypatch.setattr(engine_mod, "EMOTIONS_DIR", tmp_path)  # dossier vide
    engine.synthesize("Grr", voice, styles=["shout"])
    call = fake_model.generate_calls[0]
    assert call["prompt"] is None and "guided" not in call and call["exaggeration"] >= 1.0


def test_emotion_sample_of_the_voice_wins(engine, fake_model, voice, library, audio_factory):
    library.set_style_samples(voice.name, "angry", [str(audio_factory("colere.wav", seconds=4))])
    voice = library.get(voice.name)
    engine.synthesize("Grr", voice, styles=["angry"])
    n = len(fake_model.prompt_calls)
    assert n == 1
    assert fake_model.generate_calls[0]["prompt"] is not None
    engine.synthesize("Encore", voice, styles=["angry"])
    assert len(fake_model.prompt_calls) == n  # en cache
    engine.forget_voice(voice)
    assert not any(k.startswith(str(voice.folder)) for k in engine._guides)


def test_effect_still_processes_sound(engine, fake_model, voice):
    plain = engine.synthesize("Bonjour tout le monde", voice)
    echo = engine.synthesize("Bonjour tout le monde", voice, styles=["echo"])
    assert echo.size > plain.size and echo.dtype == np.float32
    assert fake_model.generate_calls[-1]["exaggeration"] == 0.5  # un effet n'est pas une émotion


def test_fart_inserted_between_words(engine, fake_model, voice):
    audio = engine.synthesize("pardon (fart) c'était pas moi", voice)
    assert [c["text"] for c in fake_model.generate_calls] == ["pardon", "c'était pas moi"]
    assert audio.size > 0.3 * SAMPLE_RATE


def test_fart_alone_needs_no_speech(engine, fake_model, voice):
    a = engine.synthesize("(fart)", voice)
    b = engine.synthesize("(fart)", voice)
    assert fake_model.generate_calls == []
    assert a.size != b.size  # jamais deux pareils


def test_fart_with_effect_and_emotion(engine, fake_model, voice):
    audio = engine.synthesize("(fart) oups.", voice, styles=["angry", "echo"])
    assert fake_model.generate_calls[0]["text"] == "oups!"
    assert np.isfinite(audio).all()


def test_user_example_in_engine(engine, fake_model, voice):
    text = ("(fear) J'ai peur, j'ai mal au ventre, je ne sais pas ce qui m'arrive (fart) "
            "(angry) Attaque à la bombe ! (fart) (fart) (normal) cela m'a fait du bien")
    audio = engine.synthesize(text, voice, speed=1.0, temperature=0.7)
    calls = fake_model.generate_calls
    assert [c["text"] for c in calls] == [
        "J'ai peur, j'ai mal au ventre, je ne sais pas ce qui m'arrive",
        "Attaque à la bombe !",
        "cela m'a fait du bien",
    ]
    assert calls[0]["exaggeration"] > 0.5 and calls[1]["exaggeration"] > 0.5
    assert calls[0]["prompt"] is not None and calls[1]["prompt"] is not None
    assert calls[2]["prompt"] is None and calls[2]["exaggeration"] == 0.5
    assert calls[2]["temperature"] == 0.7
    assert audio.dtype == np.float32 and np.isfinite(audio).all()


def test_voice_and_language_switch(engine, fake_model, voice, library, audio_factory):
    bob = library.create("Bob", [str(audio_factory("bob.wav"))], "fr", consent=True, engine="expressif")
    text = "(angry) salut (vox:Bob) (lang:en) hello (vox:Inconnue) toujours"
    engine.synthesize(text, voice, get_voice=library.get)
    calls = [(c["text"], c["language"]) for c in fake_model.generate_calls]
    assert calls == [("salut!", "fr"), ("hello!", "en"), ("toujours!", "en")]
    assert len(fake_model.analyze_calls) == 2  # Saumon et Bob, une seule fois chacune
    engine.synthesize("(vox:Bob) encore", voice, get_voice=library.get)
    assert len(fake_model.analyze_calls) == 2  # en cache
    assert bob.cond_path.exists()


def test_voice_switch_without_resolver_keeps_voice(engine, fake_model, voice):
    engine.synthesize("(vox:Bob) salut", voice)
    assert fake_model.generate_calls[0]["language"] == "fr"


def test_effects_not_emotions_applied_to_farts(engine, fake_model, voice, monkeypatch):
    from saumon_tts import styles as styles_mod

    seen = []
    real = styles_mod.apply_effects
    monkeypatch.setattr(styles_mod, "apply_effects",
                        lambda audio, sr, keys: seen.append(tuple(keys)) or real(audio, sr, keys))
    engine.synthesize("(angry) (echo) grr (fart) encore", voice)
    assert seen == [("angry", "echo"), ("echo",), ("angry", "echo")]


# --------------------------------------------------------------------------- moteur classique
def test_classic_voice_uses_classic_engine(engine, fake_model, fake_classic, classic_voice):
    audio = engine.synthesize("Bonjour tout le monde", classic_voice)
    assert audio.size > 0
    assert fake_model.generate_calls == [] and fake_model.analyze_calls == []
    assert len(fake_classic.speak_calls) == 1
    call = fake_classic.speak_calls[0]
    assert call["language"] == "fr" and float(call["gpt"].mean()) == 1.0
    assert classic_voice.latents_path.exists()


def test_classic_latents_cached_on_disk(engine, fake_classic, classic_voice):
    engine.synthesize("un", classic_voice)
    engine.synthesize("deux", classic_voice)
    assert len(fake_classic.latent_calls) == 1
    engine.forget_voice(classic_voice)
    engine.synthesize("trois", classic_voice)
    assert len(fake_classic.latent_calls) == 1  # relu depuis latents.pt


def test_classic_emotion_from_actor_keeps_voice_timbre(engine, fake_classic, classic_voice):
    engine.synthesize("(angry) Je suis furieux", classic_voice)
    call = fake_classic.speak_calls[-1]
    # latent de la voix (1) + écart acteur ému (5) - neutre (2) ; timbre de la voix inchangé
    assert float(call["gpt"].mean()) == 4.0
    assert float(call["spk"].mean()) == 9.0


def test_classic_emotion_from_own_sample(engine, fake_classic, classic_voice, library, audio_factory):
    library.set_style_samples("Gadget", "sad", [str(audio_factory("triste.wav"))])
    voice = library.get("Gadget")
    engine.synthesize("(sad) snif", voice)
    assert float(fake_classic.speak_calls[-1]["gpt"].mean()) == 5.0
    assert (voice.style_dir("sad") / "latents.pt").exists()


def test_classic_no_dsp_on_emotions(engine, fake_classic, classic_voice):
    plain = engine.synthesize("Bonjour à toi", classic_voice)
    angry = engine.synthesize("(sad) Bonjour à toi", classic_voice)
    assert plain.shape == angry.shape and float(abs(angry).max()) == 0.25


def test_classic_mixed_with_expressive_voice(engine, fake_model, fake_classic, classic_voice, voice):
    engine.synthesize("salut (vox:Saumon) coucou", classic_voice,
                      get_voice=lambda n: voice if n.lower() == "saumon" else None)
    assert len(fake_classic.speak_calls) == 1 and len(fake_model.generate_calls) == 1


def test_classic_refused_licence_falls_back_to_expressive(engine, fake_model, fake_classic, classic_voice):
    engine.classic_allowed = False
    engine.synthesize("Bonjour", classic_voice)
    assert fake_classic.speak_calls == [] and len(fake_model.generate_calls) == 1


def test_classic_cpu_fallback(engine, fake_classic, classic_voice):
    engine.device = "cuda"
    fake_classic.to("cuda")
    fake_classic.broken_devices.add("cuda")
    engine.synthesize("Bonjour", classic_voice)
    assert engine.device == "cpu" and fake_classic.device == "cpu"


def test_classic_lazy_load(fake_model, fake_classic, classic_voice, monkeypatch):
    FakeClassic = type(fake_classic)
    from saumon_tts import classic
    from saumon_tts.engine import TTSEngine

    created = []
    monkeypatch.setattr(classic, "ensure_model_downloaded", lambda: "dir")
    monkeypatch.setattr(classic, "ClassicModel", lambda d, dev: created.append(dev) or FakeClassic())
    eng = TTSEngine("cpu")
    eng._model = fake_model
    eng.device, eng._device_ready = "cpu", True
    assert not eng.is_loaded("classique")
    eng.synthesize("Bonjour", classic_voice)
    eng.synthesize("Encore", classic_voice)
    assert created == ["cpu"] and eng.is_loaded("classique")


def test_default_engine_is_classic(library, audio_factory):
    v = library.create("Neuve", [str(audio_factory())], "fr", consent=True)
    assert v.engine == "classique" and library.get("Neuve").is_classic


def test_set_engine(library, classic_voice):
    library.set_engine("Gadget", "expressif")
    assert library.get("Gadget").engine == "expressif"
    with pytest.raises(ValueError):
        library.set_engine("Gadget", "autre")
