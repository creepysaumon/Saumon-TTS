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
    assert call["instruction"] == ""  # voix normale : aucune consigne
    # signal + 0,15 s de silence + 0,25 s à la toute fin
    assert len(audio) == int(SAMPLE_RATE * 0.2) + int(SAMPLE_RATE * 0.15) + int(SAMPLE_RATE * 0.25)


def test_speed_is_time_stretch(engine, fake_model, voice):
    normal = engine.synthesize("Bonjour tout le monde, ça va bien ?", voice)
    fast = engine.synthesize("Bonjour tout le monde, ça va bien ?", voice, speed=1.5)
    assert fast.size < normal.size


def test_old_language_codes(engine, fake_model, voice):
    voice.language = "zh-cn"
    engine.synthesize("(sad) ni hao", voice)
    assert fake_model.generate_calls[0]["instruction"].startswith("sad")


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

    torch.save({"version": 2, "samples": voice.samples, "state": {}}, voice.cond_path)
    engine.synthesize("x", voice)
    assert fake_model.analyze_calls == [1]


def test_model_error_propagates(engine, voice):
    engine._model.fail_on = "boom"
    with pytest.raises(RuntimeError):
        engine.synthesize("boom", voice)


def test_load_is_noop_when_loaded(engine):
    assert engine.loaded and engine.load() == "cpu"


# --------------------------------------------------------------------------- téléchargement
def test_expressive_model_download(tmp_path, monkeypatch):
    """Version figée, tous les fichiers, puis plus rien à télécharger."""
    from saumon_tts.expressive import REQUIRED_FILES

    calls = []

    def fetch(url, dest, sha256, size=0):
        calls.append(url)
        dest.write_text("x")

    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(engine_mod.download, "check_space", lambda folder, needed: None)
    monkeypatch.setattr(engine_mod.download, "fetch", fetch)
    assert engine_mod.ensure_model_downloaded() == tmp_path
    assert len(calls) == 7 and all((tmp_path / f).exists() for f in REQUIRED_FILES)
    assert all(u.startswith("https://huggingface.co/openbmb/VoxCPM2/resolve/7936080b4116") for u in calls)
    engine_mod.ensure_model_downloaded()
    assert len(calls) == 7


def test_download_fails(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise OSError("coupure")

    monkeypatch.setattr(engine_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(engine_mod.download, "check_space", lambda folder, needed: None)
    monkeypatch.setattr(engine_mod.download, "_receive", broken)
    with pytest.raises(RuntimeError, match="impossible"):
        engine_mod.ensure_model_downloaded()


def test_classic_model_comes_from_the_copy_if_the_first_site_fails(tmp_path, monkeypatch):
    from saumon_tts import classic

    urls = []

    def fetch(url, dest, sha256, size=0):
        urls.append(url)
        if "/coqui/" in url:
            raise classic.download.DownloadError("404 coqui")
        dest.write_text("x")

    monkeypatch.setattr(classic, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(classic.download, "check_space", lambda folder, needed: None)
    monkeypatch.setattr(classic.download, "fetch", fetch)
    assert classic.ensure_model_downloaded() == tmp_path and (tmp_path / "model.pth").exists()
    assert "/coqui/" in urls[0] and "/tts-hub/" in urls[-1]


def test_light_engine_is_reinstalled_if_files_vanished(engine, light_voice, fake_light, monkeypatch):
    """Antivirus qui efface llama-server pendant que l'appli tourne."""
    from saumon_tts import light

    state = {"installs": 0}

    def install():
        state["installs"] += 1
        return "llama-server"

    def speak(text, lang, ref, real=fake_light.speak):
        if state["installs"] < 2:
            raise light.LightError("llama-server : fichier introuvable")
        return real(text, lang, ref)

    monkeypatch.setattr(light, "installed", lambda: False)
    monkeypatch.setattr(light, "ensure_runtime_downloaded", install)
    monkeypatch.setattr(fake_light, "speak", speak)
    assert engine.synthesize("Bonjour", light_voice).size and state["installs"] == 2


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


def test_error_on_cpu_is_raised(engine, fake_model, voice):
    fake_model.fail_on = "boum"
    with pytest.raises(RuntimeError):
        engine.synthesize("boum", voice)


def test_error_on_both_gpu_and_cpu_is_raised(engine, fake_model, voice):
    _on_gpu(engine, fake_model)

    def fail(*a, **k):
        raise RuntimeError("CUDA error: device-side assert triggered" if fake_model.device == "xpu" else "échec simulé")

    fake_model.generate = fail
    with pytest.raises(RuntimeError, match="échec simulé"):
        engine.synthesize("boum", voice)
    assert engine.device == "cpu"


@pytest.mark.parametrize("error", [
    FileNotFoundError("D:/cuda/extrait.wav"), ConnectionError("getaddrinfo failed"), ValueError("texte vide"),
    engine_mod.accel.DownloadError("modèle : CUDA"),
])
def test_other_errors_stay_on_the_card(engine, fake_model, voice, error):
    """Fichier absent, internet coupé... : la carte n'y est pour rien."""
    changes = _on_gpu(engine, fake_model)
    real = fake_model.generate

    def fail(*a, **k):
        raise error

    fake_model.generate = fail
    for _ in range(3):
        with pytest.raises(type(error)):
            engine.synthesize("Bonjour", voice)
    fake_model.generate = real
    assert engine.synthesize("Bonjour", voice).size
    assert engine.device == fake_model.device == "xpu" and changes == []


def test_unknown_error_falls_back_only_the_second_time(engine, fake_model, voice):
    """Pilotes AMD ou Intel au message inconnu : pas de moteur bloqué pour autant."""
    _on_gpu(engine, fake_model)
    real = fake_model.generate

    def generate(*a, **k):
        if fake_model.device == "xpu":
            raise RuntimeError("internal failure 0x1f")
        return real(*a, **k)

    fake_model.generate = generate
    with pytest.raises(RuntimeError):
        engine.synthesize("Un", voice)
    assert engine.device == "xpu"
    assert engine.synthesize("Deux", voice).size and engine.device == "cpu"


@pytest.fixture
def clock(monkeypatch):
    """Horloge qu'on avance à la main."""
    from types import SimpleNamespace

    now = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(engine_mod.accel, "time", SimpleNamespace(monotonic=lambda: now.t))
    return now


@pytest.fixture
def reload_on(engine, fake_model, monkeypatch):
    """Le chargement de l'expressif recharge le faux modèle sur le périphérique en cours."""
    loads = []

    def load():
        if engine._model is None:
            loads.append(engine.device)
            engine._model = fake_model.to(engine.device)
        return engine._model

    monkeypatch.setattr(engine.backends["expressif"], "load", load)
    return loads


def test_card_is_tried_again_later(engine, fake_model, voice, clock, reload_on, monkeypatch):
    changes = _on_gpu(engine, fake_model)
    real, broken = fake_model.generate, [True]

    def generate(*a, **k):
        if fake_model.device == "xpu" and broken[0]:
            raise RuntimeError("XPU out of memory")
        return real(*a, **k)

    fake_model.generate = generate
    free = [8.0]
    monkeypatch.setattr(engine_mod.accel, "free_memory", lambda torch, device: free[0])
    engine.synthesize("Un", voice)
    assert engine.device == "cpu"
    clock.t += 119
    engine.synthesize("Deux", voice)
    assert engine.device == "cpu" and reload_on == []
    clock.t += 2  # toujours en panne : un essai, puis deux fois plus d'attente
    assert engine.synthesize("Trois", voice).size
    assert engine.device == "cpu" and reload_on == ["xpu"]
    clock.t += 200
    engine.synthesize("Quatre", voice)
    assert reload_on == ["xpu"]
    broken[0], free[0] = False, 1.0
    clock.t += 50  # un jeu occupe la carte : rien n'est rechargé
    engine.synthesize("Cinq", voice)
    assert engine.device == "cpu" and reload_on == ["xpu"]
    free[0] = 8.0
    clock.t += 121
    engine.synthesize("Six", voice)
    assert engine.device == fake_model.device == "xpu" and reload_on == ["xpu", "xpu"]
    assert engine._card_retry.delay == 120 and len(changes) == 4


def test_missing_operation_is_not_tried_again(engine, fake_model, voice, clock, reload_on):
    _on_gpu(engine, fake_model)
    fake_model.broken_devices = {"xpu"}
    engine.synthesize("Un", voice)
    clock.t += 1e6
    engine.synthesize("Deux", voice)
    assert engine.device == "cpu" and reload_on == []


def test_model_lost_with_the_driver_is_reloaded(engine, fake_model, voice, reload_on):
    """Pilote redémarré : le modèle ne peut même plus quitter la carte."""
    _on_gpu(engine, fake_model)
    real_to, real = fake_model.to, fake_model.generate
    lost = [True]

    def to(device):
        if lost.pop() if lost else False:
            raise RuntimeError("CUDA error: unknown error")
        return real_to(device)

    def generate(*a, **k):
        if fake_model.device == "xpu":
            raise RuntimeError("CUDA error: unknown error")
        return real(*a, **k)

    fake_model.to, fake_model.generate = to, generate
    assert engine.synthesize("Bonjour", voice).size
    assert reload_on == ["cpu"]


def test_classic_comes_back_to_the_card(engine, fake_classic, classic_voice, clock, monkeypatch):
    from saumon_tts import classic

    monkeypatch.setattr(classic, "ensure_model_downloaded", lambda: "dir")
    monkeypatch.setattr(classic, "ClassicModel", lambda d, dev: fake_classic.to(dev))
    monkeypatch.setattr(engine_mod.accel, "free_memory", lambda torch, device: None)
    engine.device, engine._card = "cpu", "xpu"
    engine.synthesize("Bonjour", classic_voice)
    assert fake_classic.device == "xpu" and engine._card is None


# --------------------------------------------------------------------------- émotions
def test_emotion_is_played_by_the_model(engine, fake_model, voice):
    """(angry) : consigne écrite donnée au modèle, et AUCUN effet sonore."""
    plain = engine.synthesize("Tu as perdu.", voice)
    angry = engine.synthesize("Tu as perdu.", voice, styles=["angry"])
    call = fake_model.generate_calls[-1]
    assert call["text"] == "Tu as perdu!" and call["instruction"] == "en colère, crie"
    assert np.array_equal(plain, angry)  # même signal : pas de traitement du son


def test_emotion_instruction_follows_text_language(engine, fake_model, voice):
    engine.synthesize("(angry) salut (lang:en) hello", voice)
    assert [c["instruction"] for c in fake_model.generate_calls] == ["en colère, crie", "angry, shouting"]


def test_several_emotions_are_combined(engine, fake_model, voice):
    engine.synthesize("oh", voice, styles=["sad", "asmr"])
    asked = fake_model.generate_calls[0]["instruction"]
    assert "triste" in asked and "chuchote" in asked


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


def test_emotion_sample_of_the_voice_wins(engine, fake_model, voice, library, audio_factory):
    library.set_style_samples(voice.name, "angry", [str(audio_factory("colere.wav", seconds=4))])
    voice = library.get(voice.name)
    engine.synthesize("Grr", voice, styles=["angry"])
    assert len(fake_model.emotion_calls) == 1
    call = fake_model.generate_calls[0]
    assert float(call["voice"].ref.mean()) == 1.0 and call["instruction"]  # référence : l'extrait d'émotion
    engine.synthesize("Encore", voice, styles=["angry"])
    assert len(fake_model.emotion_calls) == 1  # en cache
    engine.synthesize("Normal", voice)
    assert float(fake_model.generate_calls[-1]["voice"].ref.mean()) == 0.0
    engine.forget_voice(voice)
    assert not any(k.startswith(str(voice.folder)) for k in engine.backends["expressif"].guides.keys())


def test_effect_still_processes_sound(engine, fake_model, voice):
    plain = engine.synthesize("Bonjour tout le monde", voice)
    echo = engine.synthesize("Bonjour tout le monde", voice, styles=["echo"])
    assert echo.size > plain.size and echo.dtype == np.float32
    assert fake_model.generate_calls[-1]["instruction"] == ""  # un effet n'est pas une émotion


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
    assert "effrayé" in calls[0]["instruction"] and "colère" in calls[1]["instruction"]
    assert calls[2]["instruction"] == ""
    assert audio.dtype == np.float32 and np.isfinite(audio).all()


def test_voice_and_language_switch(engine, fake_model, voice, library, audio_factory):
    bob = library.create("Bob", [str(audio_factory("bob.wav"))], "fr", consent=True, engine="expressif")
    text = "(angry) salut (vox:Bob) (lang:en) hello (vox:Inconnue) toujours"
    engine.synthesize(text, voice, get_voice=library.get)
    calls = [(c["text"], c["instruction"]) for c in fake_model.generate_calls]
    assert calls == [("salut!", "en colère, crie"), ("hello!", "angry, shouting"), ("toujours!", "angry, shouting")]
    assert len(fake_model.analyze_calls) == 2  # Saumon et Bob, une seule fois chacune
    engine.synthesize("(vox:Bob) encore", voice, get_voice=library.get)
    assert len(fake_model.analyze_calls) == 2  # en cache
    assert bob.cond_path.exists()


def test_voice_switch_without_resolver_keeps_voice(engine, fake_model, voice):
    engine.synthesize("(vox:Bob) salut", voice)
    assert fake_model.generate_calls[0]["text"] == "salut"
    assert len(fake_model.analyze_calls) == 1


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


def test_classic_latents_from_30_seconds_are_recomputed(engine, fake_classic, classic_voice):
    import torch

    old = {"samples": classic_voice.samples, "gpt": torch.zeros(1, 32, 4), "spk": torch.zeros(1, 512, 1)}
    torch.save(old, classic_voice.latents_path)  # cache des versions précédentes
    engine.synthesize("un", classic_voice)
    assert len(fake_classic.latent_calls) == 1
    assert torch.load(classic_voice.latents_path)["seconds"] == 60


def test_classic_reads_60_seconds():
    from saumon_tts.classic import ClassicModel

    seen = {}
    model = ClassicModel.__new__(ClassicModel)
    model.xtts = type("X", (), {"get_conditioning_latents": lambda self, **kw: seen.update(kw)})()
    model.latents(["a.wav"])
    assert seen["gpt_cond_len"] == 60 and seen["max_ref_length"] == 60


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


def _count_pitch(monkeypatch):
    from saumon_tts import expressive

    calls = []
    real = expressive.median_pitch
    monkeypatch.setattr(expressive, "median_pitch", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_classic_pitch_only_for_an_actor_emotion(engine, fake_classic, classic_voice, library, audio_factory,
                                                 monkeypatch):
    """La hauteur de la voix ne sert qu'à choisir l'acteur d'une émotion fournie par l'appli."""
    calls = _count_pitch(monkeypatch)
    engine.synthesize("Bonjour à toi", classic_voice)
    library.set_style_samples("Gadget", "sad", [str(audio_factory("triste.wav"))])
    engine.synthesize("(sad) snif", library.get("Gadget"))
    assert calls == []  # phrase neutre, émotion avec son propre extrait : jamais analysée
    engine.synthesize("(angry) Je suis furieux", classic_voice)
    engine.synthesize("(angry) Encore", classic_voice)
    assert calls == [1]  # une fois, puis gardée en mémoire
    assert float(fake_classic.speak_calls[-1]["gpt"].mean()) == 4.0  # même acteur, même ton


def test_classic_no_dsp_on_emotions(engine, fake_classic, classic_voice):
    plain = engine.synthesize("Bonjour à toi", classic_voice)
    angry = engine.synthesize("(sad) Bonjour à toi", classic_voice)
    assert plain.shape == angry.shape and abs(float(abs(angry).max()) - float(abs(plain).max())) < 1e-6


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


def test_default_engine_is_light(library, audio_factory):
    v = library.create("Neuve", [str(audio_factory())], "fr", consent=True)
    assert v.engine == "leger" and library.get("Neuve").is_light


def test_old_voice_without_engine_stays_classic(library, voice):
    """Voix d'avant le choix du moteur : classique, et c'est écrit pour de bon."""
    import json

    meta = voice.folder / "meta.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    del data["engine"]
    meta.write_text(json.dumps(data), encoding="utf-8")
    assert library.get("Saumon").is_classic
    assert json.loads(meta.read_text(encoding="utf-8"))["engine"] == "classique"


def test_set_engine(library, classic_voice):
    library.set_engine("Gadget", "expressif")
    assert library.get("Gadget").engine == "expressif"
    with pytest.raises(ValueError):
        library.set_engine("Gadget", "autre")


def test_classic_sound_is_resampled(engine, fake_classic, classic_voice):
    """Le classique sort à 24 kHz, l'appli joue à SAMPLE_RATE : la durée ne change pas."""
    audio = engine.synthesize("Bonjour tout le monde", classic_voice)
    assert abs(audio.size / SAMPLE_RATE - (0.2 + 0.15 + 0.25)) < 0.01


# --------------------------------------------------------------------------- moteur expressif (VoxCPM2)
@pytest.mark.parametrize("raw, clean", [
    ("(blabla) salut", "blabla, salut"), ("salut (mdr) toi", "salut, mdr, toi"), ("bravo (lol) !", "bravo, lol!"),
    ("{ni3}", "ni3"), ("3,5 euros", "3,5 euros"), ("()", ""), ("Ça va ? (non)", "Ça va ? non"),
])
def test_chat_cannot_give_instructions(raw, clean):
    """VoxCPM2 prend une parenthèse en tête pour une consigne : celles du chat sont lues."""
    from saumon_tts.expressive import clean_text

    out = clean_text(raw)
    assert out.replace(" ", "") == clean.replace(" ", "") and not set(out) & set("(){}")


def test_generate_gives_the_instruction_first():
    import torch

    from saumon_tts.expressive import ExpressiveModel, VoiceCond

    seen = {}

    class Tts:
        text_tokenizer = staticmethod(str.split)

        def generate_with_prompt_cache(self, **kw):
            seen.update(kw)
            return torch.zeros(1, 480), None, None

    model = ExpressiveModel.__new__(ExpressiveModel)
    model.tts = Tts()
    wav = model.generate("(calme) salut", VoiceCond("ref"), "en colère")
    assert seen["target_text"].startswith("(en colère)calme") and wav.shape == (480,)
    assert seen["prompt_cache"] == {"ref_audio_feat": "ref", "mode": "reference"}
    assert seen["retry_badcase_ratio_threshold"] > 6  # texte court : pas d'essais pour rien
    model.generate("mot " * 30, VoiceCond("ref"))
    assert seen["retry_badcase_ratio_threshold"] == 6
    seen.clear()
    assert model.generate("()", VoiceCond("ref"), "en colère").size == 0 and not seen


def test_old_model_removed_after_loading(tmp_path, monkeypatch):
    from saumon_tts import expressive
    from saumon_tts.engine import TTSEngine

    old = tmp_path / "chatterbox"
    old.mkdir()
    (old / "ve.pt").write_text("x")
    monkeypatch.setattr(engine_mod, "OLD_MODEL_DIR", old)
    monkeypatch.setattr(engine_mod, "ensure_model_downloaded", lambda: tmp_path)

    def broken(*a):
        raise RuntimeError("modèle illisible")

    monkeypatch.setattr(expressive, "ExpressiveModel", broken)
    with pytest.raises(RuntimeError):
        TTSEngine("cpu").load(["expressif"])
    assert old.exists()  # le nouveau n'a pas marché : on ne touche à rien
    monkeypatch.setattr(expressive, "ExpressiveModel", lambda d, dev: object())
    TTSEngine("cpu").load(["expressif"])
    assert not old.exists()


def test_intel_gpu_keeps_classic_on_gpu(tmp_path, monkeypatch):
    from saumon_tts import expressive
    from saumon_tts.engine import TTSEngine

    created = []
    monkeypatch.setattr(engine_mod, "OLD_MODEL_DIR", tmp_path / "absent")
    monkeypatch.setattr(engine_mod, "ensure_model_downloaded", lambda: tmp_path)
    monkeypatch.setattr(expressive, "ExpressiveModel", lambda d, dev: created.append(dev) or object())
    eng = TTSEngine("xpu")
    eng.device, eng._device_ready = "xpu", True
    eng.load(["expressif"])
    assert created == ["cpu"] and eng.device == "xpu"


@pytest.mark.parametrize("free_gb, kept", [(1, False), (12, True)])
def test_other_engine_unloaded_when_gpu_is_small(monkeypatch, fake_model, fake_classic, free_gb, kept):
    import torch

    from saumon_tts.engine import TTSEngine

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free_gb * 2**30, 16 * 2**30))
    monkeypatch.setattr(engine_mod.accel, "windows_memory_used", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    eng = TTSEngine("cuda")
    eng.device, eng._device_ready = "cuda", True
    eng._classic = fake_classic
    eng._make_room("expressif")
    assert (eng._classic is fake_classic) is kept


@pytest.fixture
def small_gpu(monkeypatch, engine, fake_light):
    """Carte simulée : chaque moteur chargé occupe sa place ; small_gpu(Go) choisit sa taille."""
    size = {"expressif": 1.1, "classique": 0.9, "leger": 0.8}
    monkeypatch.setattr(engine_mod.accel, "release_memory", lambda torch, device: None)
    engine.requested_device = engine.device = "cuda"
    engine._model = engine._classic = None

    def card(total):
        def free(torch, device):
            used = [e for e in size if engine.is_loaded(e) and not (e == "leger" and fake_light.cpu)]
            return total - sum(size[e] for e in used)

        monkeypatch.setattr(engine_mod.accel, "free_memory", free)
        return engine

    return card


def test_big_engine_stops_the_light_one_only_if_needed(small_gpu, fake_classic, fake_light):
    eng = small_gpu(2.4)
    eng._classic, eng._light = fake_classic, fake_light
    assert eng._make_room("expressif") and eng._classic is None and eng._light is fake_light
    eng = small_gpu(1.7)
    assert eng._make_room("expressif") and eng._light is None and fake_light.closed


def test_light_engine_never_evicts_a_busy_one(small_gpu, fake_model, monkeypatch):
    """Voix légères et expressives qui alternent : pas de rechargement du gros moteur à chaque message."""
    created = []
    monkeypatch.setattr(engine_mod.light, "LightModel",
                        lambda s, d, cpu: created.append(cpu) or type(
                            "L", (), {"cpu": cpu, "retry": engine_mod.accel.CardRetry()})())
    eng = small_gpu(1.6)
    eng._model = fake_model
    eng._last_used["expressif"] = engine_mod.time.monotonic()
    eng.load_light()
    assert created == [True] and eng._model is fake_model  # plus de place : sur le processeur
    eng._light = None
    eng._last_used["expressif"] -= engine_mod.IDLE_SECONDS + 1
    eng.load_light()
    assert created == [True, False] and eng._model is None


def test_light_engine_returns_when_the_card_is_free(small_gpu, fake_light, light_voice, clock, fake_model):
    eng = small_gpu(1.6)
    eng._model, fake_light.cpu = fake_model, True  # carte pleine au démarrage
    eng._last_used["expressif"] = engine_mod.time.monotonic()
    eng._light = fake_light
    fake_light.retry.postpone()
    eng.synthesize("Un", light_voice)
    assert fake_light.cpu
    clock.t += 121
    eng.synthesize("Deux", light_voice)
    assert fake_light.cpu  # toujours pleine
    eng._model = None
    clock.t += 121
    eng.synthesize("Trois", light_voice)
    assert not fake_light.cpu
    fake_light.cpu, eng.requested_device = True, "cpu"  # processeur choisi dans les réglages
    clock.t += 1e6
    eng.synthesize("Quatre", light_voice)
    assert fake_light.cpu


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_nothing_unloaded_when_free_memory_is_unknown(engine, fake_model, fake_classic, device):
    engine.device = device
    assert all(engine._make_room(e) for e in ("expressif", "classique", "leger"))
    assert engine._model is fake_model and engine._classic is fake_classic


def test_unused_engines_are_released(engine, fake_model, fake_light):
    engine._light = fake_light
    engine.release_unused(lambda: {"expressif"})
    assert engine._model is fake_model and engine._classic is None
    assert engine._light is None and fake_light.closed


def test_release_waits_for_the_engine_then_checks_again(engine, fake_classic):
    """Une voix repasse au classique pendant qu'une phrase occupe le moteur : il n'est pas déchargé."""
    import threading

    used = {"expressif"}
    with engine.lock:
        thread = threading.Thread(target=engine.release_unused, args=(lambda: used,))
        thread.start()
        used.add("classique")
    thread.join(5)
    assert engine._classic is fake_classic


@pytest.mark.parametrize("first, second", [("expressif", "classique"), ("classique", "expressif")])
def test_big_engines_take_turns_on_a_small_card(small_gpu, voice, classic_voice, fake_model, fake_classic,
                                                tmp_path, monkeypatch, first, second):
    """Il reste 2 Go sur la carte : jamais les deux gros moteurs à la fois, et chaque voix est lue."""
    from saumon_tts import classic, expressive

    monkeypatch.setattr(classic, "ensure_model_downloaded", lambda: "dir")
    monkeypatch.setattr(classic, "ClassicModel", lambda d, dev: fake_classic)
    monkeypatch.setattr(engine_mod, "ensure_model_downloaded", lambda: tmp_path)
    monkeypatch.setattr(expressive, "ExpressiveModel", lambda d, dev: fake_model)
    monkeypatch.setattr(engine_mod, "OLD_MODEL_DIR", tmp_path / "absent")
    eng = small_gpu(2)
    eng.device = "cpu"  # les faux latents ne quittent pas le processeur ; seule la mémoire est simulée
    voices = {"expressif": voice, "classique": classic_voice}
    for name in (first, second, first):
        assert eng.synthesize("Bonjour", voices[name]).size
        assert eng.is_loaded(name) and not eng.is_loaded({"expressif": "classique", "classique": "expressif"}[name])


# --------------------------------------------------------------------------- fin des phrases
def _stop_signals(hook, raw):
    """Ce que le modèle voit, pas après pas, pour ses propres signaux de fin `raw`."""
    import torch

    out = []
    for stop in raw:
        logits = torch.tensor([[0.0, 5.0]] if stop else [[5.0, 0.0]])
        forced = hook(None, None, logits)
        out.append(int((logits if forced is None else forced).argmax()))
        if out[-1]:
            break
    return out


def test_stop_signal_is_delayed():
    """VoxCPM2 s'arrête souvent avant la fin de la dernière syllabe : on génère un peu plus."""
    from saumon_tts.expressive import LateStop

    hook = LateStop(3)
    assert _stop_signals(hook, [0] * 5 + [1] + [0] * 9) == [0] * 8 + [1]
    assert hook.late
    hook.reset()
    assert not hook.late
    assert _stop_signals(hook, [1, 1, 1, 0, 0]) == [1]  # tout premiers pas : c'est le modèle qui filtre
    hook.reset()
    assert _stop_signals(hook, [0] * 6) == [0] * 6 and not hook.late


def test_trim_tail_keeps_the_last_syllable():
    from saumon_tts.expressive import trim_tail

    sr = 48000
    t = np.arange(sr) / sr
    voice = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    # la voix dure 1 s, le modèle voulait s'arrêter à 0,8 s ; puis du calme et un mot en trop
    audio = np.concatenate([voice, np.zeros(sr // 5, np.float32), voice[: sr // 10]])
    out = trim_tail(audio, sr, int(0.8 * sr))
    assert np.array_equal(out[:sr], audio[:sr])          # rien n'est mangé
    assert sr <= out.size <= int(1.15 * sr)              # le mot en trop est retiré
    out = trim_tail(voice, sr, int(0.8 * sr))            # jamais de silence : tout, avec un fondu
    assert out.size == voice.size and abs(out[-1]) < 1e-6
    assert trim_tail(voice, sr, 0) is voice


@pytest.mark.parametrize("speed", [0.8, 1.0, 1.4])
def test_end_of_sentence_is_kept(engine, fake_model, fake_classic, voice, classic_voice, speed):
    """Un « clac » sur les 20 dernières ms du modèle s'entend encore, suivi d'un silence."""
    def ending(sr):
        wav = np.full(sr, 0.1, dtype=np.float32)
        wav[-sr // 50:] = 0.8
        return wav

    fake_model.generate = lambda *a, **k: ending(48000)
    fake_classic.speak = lambda *a, **k: ending(24000)
    for v in (voice, classic_voice):
        audio = engine.synthesize("On a perdu la partie.", v, speed=speed)
        tail = int(SAMPLE_RATE * 0.25)
        assert np.abs(audio[-tail:]).max() < 1e-4
        assert np.abs(audio[:-tail]).max() > 0.5


# --------------------------------------------------------------------------- caches reçus d'ailleurs
class _Piege:
    """Objet qui exécute du code quand pickle le relit (dossier de voix piégé)."""

    def __init__(self, temoin):
        self.temoin = str(temoin)

    def __reduce__(self):
        return (open, (self.temoin, "w"))


@pytest.mark.parametrize("engine_name", ["expressif", "classique"])
def test_trapped_cache_runs_no_code_and_is_rebuilt(engine, voice, classic_voice, fake_model, fake_classic,
                                                   tmp_path, engine_name):
    import torch

    v = voice if engine_name == "expressif" else classic_voice
    path = v.cond_path if engine_name == "expressif" else v.latents_path
    temoin = tmp_path / "code-execute"
    torch.save({"version": 3, "samples": v.samples, "state": _Piege(temoin)}, path)
    assert engine.synthesize("Bonjour", v).size
    assert not temoin.exists()
    assert len(fake_model.analyze_calls) + len(fake_classic.latent_calls) == 1  # voix réanalysée
    assert torch.load(path, weights_only=True)["samples"] == v.samples          # cache sain, relu ensuite


# --------------------------------------------------------------------------- durée du moteur classique
@pytest.fixture
def classic_takes():
    """Vrai ClassicModel sur un faux XTTS : chaque essai rend le son suivant, coupé à la limite."""
    from types import SimpleNamespace

    from saumon_tts.classic import CODES_PER_SECOND, SR, ClassicModel

    def make(*seconds):
        left, limits = list(seconds), []

        def inference(text, *a, **k):
            limits.append(model.xtts.gpt.max_gen_mel_tokens / CODES_PER_SECOND)
            s = left.pop(0)
            t = np.arange(int(SR * min(abs(s), limits[-1]))) / SR
            return {"wav": (0.3 * np.sin(1400 * t) * (s > 0)).astype(np.float32)}

        model = ClassicModel.__new__(ClassicModel)
        model.xtts = SimpleNamespace(gpt=SimpleNamespace(max_gen_mel_tokens=533), inference=inference)
        return model, limits

    return make


def speak_seconds(model, text="Salut à tous"):
    from saumon_tts.classic import SR

    return model.speak(text, "fr", None, None).size / SR


def test_classic_endless_sentence_is_asked_again_once(classic_takes):
    model, limits = classic_takes(24, 1.2)
    assert speak_seconds(model) == pytest.approx(1.2, abs=0.01)
    assert len(limits) == 2 and limits[0] == pytest.approx(8.2, abs=0.1)  # et non 25 s
    assert model.xtts.gpt.max_gen_mel_tokens == 533
    model, limits = classic_takes(24, 24)
    assert speak_seconds(model) < 8.3 and len(limits) == 2


def test_classic_mute_sentence_is_asked_again(classic_takes):
    assert speak_seconds(classic_takes(-2, 1.5)[0]) == pytest.approx(1.5, abs=0.01)
    assert speak_seconds(classic_takes(-2, -2)[0]) == 0


@pytest.mark.parametrize("text, seconds", [
    ("Salut tout le monde, bienvenue sur le stream.", 12.0),  # 3,7 caractères par seconde
    ("06 12 34 56 78", 10.0), ("你好大家好欢迎来到直播间", 8.0), ("Oui.", 5.0),
    ("mot " * 55, 24.0),
])
def test_classic_slow_voice_is_not_cut(classic_takes, text, seconds):
    model, limits = classic_takes(seconds)
    assert speak_seconds(model, text) == pytest.approx(seconds, abs=0.01) and len(limits) == 1


def test_classic_limit_restored_after_an_error(classic_takes):
    model, _ = classic_takes()
    with pytest.raises(IndexError):
        model.speak("Salut", "fr", None, None)
    assert model.xtts.gpt.max_gen_mel_tokens == 533
