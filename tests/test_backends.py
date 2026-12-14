"""Registre des moteurs : règle de choix, quatrième moteur fictif, caches liés aux fichiers.

Le moteur « Écho » n'existe que dans ces tests : il montre qu'un nouveau moteur s'ajoute
sans toucher à TTSEngine (voir ARCHITECTURE.md, « Ajouter un moteur »).
"""

import os

import numpy as np
import pytest

from saumon_tts import engine as engine_mod
from saumon_tts import voices as voices_mod
from saumon_tts.engine import MemoryCache, TTSEngine, engines_for, files_signature, resolve_engine


# --------------------------------------------------------------------------- règle de choix
def test_resolution_rules():
    assert resolve_engine("leger") == "leger"
    assert resolve_engine("expressif") == "expressif"
    assert resolve_engine("classique", classic_allowed=True) == "classique"
    assert resolve_engine("classique", classic_allowed=False) == "expressif"  # licence refusée
    assert resolve_engine("moteur-de-2030") == "expressif"  # fiche d'une version plus récente


def test_engines_to_keep_loaded():
    assert engines_for([]) == ["leger"]  # aucune voix : le léger, prêt pour la première
    assert engines_for(["expressif", "leger", "classique"]) == ["leger", "classique", "expressif"]
    assert engines_for(["classique", "leger"], classic_allowed=False) == ["leger", "expressif"]


def test_engine_of_voice_follows_license(engine, classic_voice):
    assert engine.engine_for(classic_voice) == "classique" and engine.uses_classic(classic_voice)
    engine.classic_allowed = False
    assert engine.engine_for(classic_voice) == "expressif" and not engine.uses_classic(classic_voice)


# --------------------------------------------------------------------------- quatrième moteur
class EchoBackend:
    """Moteur fictif : rend un bip par morceau de texte. Il gère ses pannes lui-même (EchoError)."""

    code = "echo"
    vram_needed = 0.5
    needs_license = False
    follows_card = False
    patient = False
    max_chars = 40
    own_errors = ()

    loads = 0

    def __init__(self, host):
        self.host = host
        self.model = None
        self.cache = MemoryCache()
        self.chunks = []

    def load(self):
        if self.model is None:
            EchoBackend.loads += 1
            self.model = object()
        return self.model

    def unload(self):
        self.model = None

    def on_card(self):
        return self.model is not None

    def to_cpu(self):
        pass

    def prepare(self, voice):
        self.load()
        self.cache.put(str(voice.folder), "analyse", files_signature(voice.sample_paths, voice.created))

    def speak(self, voice, chunks, lang, keys, temperature):
        self.prepare(voice)
        for chunk in chunks:
            self.chunks.append(chunk)
            yield np.full(4800, 0.1, dtype=np.float32)

    def forget(self, folder):
        self.cache.forget(folder)

    def close(self):
        self.model = None


@pytest.fixture
def echo(monkeypatch, fake_model, fake_classic):
    monkeypatch.setitem(engine_mod.BACKENDS, "echo", EchoBackend)
    monkeypatch.setattr(voices_mod, "ENGINES", (*voices_mod.ENGINES, "echo"))
    EchoBackend.loads = 0
    eng = TTSEngine("cpu")
    eng._model, eng._classic, eng.device, eng._device_ready = fake_model, fake_classic, "cpu", True
    return eng


@pytest.fixture
def echo_voice(library, audio_factory, echo):
    return library.create("Écho", [str(audio_factory("echo.mp3"))], "fr", consent=True, engine="echo")


def test_fourth_engine_speaks_without_touching_the_others(echo, echo_voice, fake_model, fake_classic, fake_light):
    assert echo_voice.engine == "echo" and echo.engine_for(echo_voice) == "echo"
    audio = echo.synthesize("Une phrase assez longue pour être coupée en deux morceaux. Et voilà.", echo_voice)
    backend = echo.backends["echo"]
    assert audio.size and len(backend.chunks) == 2 and all(len(c) <= 40 for c in backend.chunks)
    assert fake_model.generate_calls == [] and fake_classic.speak_calls == [] and fake_light.calls == []


def test_fourth_engine_mixed_with_others_in_one_message(echo, echo_voice, voice, fake_model):
    get = {"Écho": echo_voice, "Saumon": voice}.get
    echo.synthesize("Bonjour (vox:Écho) salut", voice, get_voice=get)
    assert [c["text"] for c in fake_model.generate_calls] == ["Bonjour"]
    assert echo.backends["echo"].chunks == ["salut"]


def test_fourth_engine_load_order_and_release(echo, echo_voice):
    assert echo.engines_for([echo_voice]) == ["echo"]
    for _ in range(5):  # chargé puis déchargé plusieurs fois de suite
        echo.load(["echo"])
        assert echo.is_loaded("echo")
        echo.release_unused(lambda: {"leger"})
        assert not echo.is_loaded("echo")
    assert EchoBackend.loads == 5


def test_fourth_engine_gives_its_place_on_the_card(echo, monkeypatch):
    monkeypatch.setattr(engine_mod.accel, "release_memory", lambda torch, device: None)
    echo.backends["echo"].load()
    echo._model = None
    free = {"value": 0.2}
    monkeypatch.setattr(engine_mod.accel, "free_memory",
                        lambda torch, device: free["value"] + (0.0 if echo.is_loaded("echo") else 1.5))
    echo._classic = None
    assert echo._make_room("expressif") and not echo.is_loaded("echo")


def test_fourth_engine_forgets_voice(echo, echo_voice):
    echo.prepare_voice(echo_voice)
    assert len(echo.backends["echo"].cache) == 1
    echo.forget_voice(echo_voice)
    assert len(echo.backends["echo"].cache) == 0


# --------------------------------------------------------------------------- caches liés aux fichiers
def test_recreated_voice_never_reuses_old_analysis(engine, fake_model, library, audio_factory):
    """Voix supprimée puis recréée sous le même nom, sans que l'interface ait oublié l'ancienne :
    même dossier, mêmes noms d'extraits, mais une autre incarnation."""
    first = library.create("Bob", [str(audio_factory("a.mp3"))], "fr", consent=True, engine="expressif")
    engine.prepare_voice(first)
    library.delete("Bob")
    second = library.create("Bob", [str(audio_factory("b.mp3", seconds=9))], "fr", consent=True,
                            engine="expressif")
    assert second.folder == first.folder and second.samples == first.samples
    engine.prepare_voice(second)
    assert len(fake_model.analyze_calls) == 2


@pytest.mark.parametrize("make", ["voice", "light_voice", "classic_voice"])
def test_changed_sample_is_analysed_again_without_forget(request, engine, fake_model, fake_classic, make,
                                                         monkeypatch):
    """Un extrait remplacé sur le disque (nettoyage, retour aux originaux) : la mémoire ne sert plus,
    même si personne n'a appelé forget_voice()."""
    import soundfile as sf

    refs = []
    real_reference = engine_mod.light.reference
    monkeypatch.setattr(engine_mod.light, "reference", lambda s, calm=True: refs.append(1) or real_reference(s, calm))
    analyses = {"voice": lambda: len(fake_model.analyze_calls), "light_voice": lambda: len(refs),
                "classic_voice": lambda: len(fake_classic.latent_calls)}[make]
    v = request.getfixturevalue(make)
    engine.prepare_voice(v)
    engine.prepare_voice(v)
    assert analyses() == 1  # en mémoire
    sample = v.folder / v.samples[0]
    audio, sr = sf.read(sample)
    sf.write(sample, audio * 0.5, sr)
    st = os.stat(sample)
    os.utime(sample, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # horloges de fichiers grossières
    v.drop_caches()  # comme le nettoyage
    engine.prepare_voice(v)
    assert analyses() == 2


def test_memory_cache_signature_and_forget():
    cache = MemoryCache()
    cache.put("voix/bob", 1, ("a",))
    cache.put("voix/bob#angry", 2, ("b",))
    cache.put("voix/bobby", 3, ("c",))
    assert cache.get("voix/bob", ("a",)) == 1 and cache.get("voix/bob", ("autre",)) is None
    cache.forget("voix/bob")
    assert cache.keys() == ["voix/bobby"]


def test_signature_of_missing_file(tmp_path):
    assert files_signature([tmp_path / "absent.wav"], 1.0) == (1.0, (("absent.wav", None, None),))


# --------------------------------------------------------------------------- extrait imité du léger sur disque
@pytest.fixture
def counted_refs(monkeypatch):
    refs = []
    real = engine_mod.light.reference
    monkeypatch.setattr(engine_mod.light, "reference", lambda s, calm=True: refs.append(calm) or real(s, calm))
    return refs


def _relaunch():
    """Nouveau moteur, mémoire vide : comme au lancement suivant de l'appli."""
    fresh = TTSEngine("cpu")
    fresh._device_ready = True
    return fresh


def test_light_reference_is_kept_on_disk_for_the_next_launch(engine, light_voice, counted_refs):
    first = engine.backends["leger"].ref(light_voice)
    assert counted_refs == [True] and (light_voice.folder / engine_mod.REF_FILE).exists()
    again = _relaunch().backends["leger"].ref(light_voice)
    assert again == first and counted_refs == [True]  # relu, pas recalculé


def test_light_reference_on_disk_follows_the_samples(engine, light_voice, counted_refs):
    import soundfile as sf

    engine.backends["leger"].ref(light_voice)
    sample = light_voice.folder / light_voice.samples[0]
    audio, sr = sf.read(sample)
    sf.write(sample, audio * 0.5, sr)
    st = os.stat(sample)
    os.utime(sample, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    _relaunch().backends["leger"].ref(light_voice)  # même sans drop_caches : signature différente
    assert counted_refs == [True, True]
    light_voice.drop_caches()
    assert not (light_voice.folder / engine_mod.REF_FILE).exists()


def test_light_emotion_reference_on_disk_is_not_a_sample(engine, light_voice, library, audio_factory,
                                                          counted_refs):
    library.set_style_samples("Plume", "angry", [str(audio_factory("colere.wav"))])
    voice = library.get("Plume")
    engine.backends["leger"].ref(voice, ("angry",))
    assert (voice.style_dir("angry") / engine_mod.REF_FILE).exists()
    assert not any(p.endswith(engine_mod.REF_FILE) for p in voice.style_samples("angry") + voice.all_samples())
    _relaunch().backends["leger"].ref(voice, ("angry",))
    assert counted_refs == [False]


def test_damaged_light_reference_is_computed_again(engine, light_voice, counted_refs):
    (light_voice.folder / engine_mod.REF_FILE).write_bytes(b"abime")
    ref = engine.backends["leger"].ref(light_voice)
    assert ref and counted_refs == [True]
    assert _relaunch().backends["leger"].ref(light_voice) == ref and counted_refs == [True]
