"""Cycle de vie des voix (VoiceService), sans interface graphique.

Les croisements entre fils sont provoqués par des événements, jamais par des attentes au hasard.
"""

import subprocess
import sys
import threading
from pathlib import Path

import pytest

from saumon_tts.cleanup import CleanResult
from saumon_tts.voice_service import VoiceService

ROOT = Path(__file__).resolve().parent.parent


class RecordingCleaner:
    """Nettoyeur simulé : garde la trace de ce qu'il fait ; `during(src)` s'exécute pendant le travail."""

    def __init__(self, journal, during=None):
        self.journal = journal
        self.during = during
        self.busy = 0
        self.most_at_once = 0
        self._count = threading.Lock()

    def __call__(self, src, dst):
        with self._count:
            self.busy += 1
            self.most_at_once = max(self.most_at_once, self.busy)
        try:
            self.journal.append(("nettoie", Path(src).name))
            if self.during:
                self.during(src)
            Path(dst).write_bytes(Path(src).read_bytes())
            return CleanResult(True, -10.0, 8.0)
        finally:
            with self._count:
                self.busy -= 1

    def release(self):
        self.journal.append(("libère", ""))


@pytest.fixture
def journal():
    return []


@pytest.fixture
def service(library, engine, journal):
    real = engine.prepare_voice

    def prepare(voice):
        journal.append(("prépare", voice.name))
        real(voice)

    engine.prepare_voice = prepare
    return VoiceService(library, engine, RecordingCleaner(journal))


def test_no_qt_needed():
    """Les services et le cœur de l'appli se chargent sans PySide6."""
    code = ("import sys; import saumon_tts.voice_service, saumon_tts.engine, saumon_tts.player, "
            "saumon_tts.commands, saumon_tts.chat_base; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('PySide6', 'shiboken6')]; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


# --------------------------------------------------------------------------- création
def test_create_prepares_the_voice(service, audio_factory, journal, fake_model):
    done = service.create("Bob", [str(audio_factory())], "fr", "expressif", clean=False)
    assert done.voice.name == "Bob" and done.not_ready is None
    assert fake_model.analyze_calls == [1] and ("prépare", "Bob") in journal


def test_voice_kept_when_its_engine_fails(service, audio_factory, engine):
    def broken(voice):
        raise RuntimeError("carte en panne")

    engine.prepare_voice = broken
    done = service.create("Bob", [str(audio_factory())], "fr", "expressif", clean=False)
    assert isinstance(done.not_ready, RuntimeError)
    assert service.library.get("Bob") is not None and done.voice.folder.is_dir()


def test_creation_error_leaves_nothing(service, audio_factory, tmp_path):
    short = audio_factory("court.wav", seconds=1)
    with pytest.raises(ValueError):
        service.create("Bob", [str(short)], "fr", "expressif", clean=False)
    assert service.library.names() == [] and list(service.library.root.iterdir()) == []


def test_separator_released_before_preparing(service, noisy_audio, journal):
    service.create("Bob", [str(noisy_audio())], "fr", "expressif", clean=True)
    steps = [step for step, _ in journal]
    assert steps.index("libère") < steps.index("prépare")


def test_engine_loaded_on_demand_with_announcements(service, audio_factory, engine, monkeypatch):
    loaded, said = [], []
    engine._model = None
    monkeypatch.setattr(type(engine), "load", lambda self, engines: loaded.extend(engines)
                        or setattr(self, "_model", type("M", (), {"analyze_voice": lambda s, x: None})()))
    engine.prepare_voice = lambda voice: None
    done = service.create("Bob", [str(audio_factory())], "fr", "expressif", clean=False,
                          on_loading=lambda e: said.append(("charge", e)),
                          on_loaded=lambda e: said.append(("prêt", e)))
    assert done.not_ready is None and loaded == ["expressif"]
    assert said == [("charge", "expressif"), ("prêt", "expressif")]


def test_classic_without_license_is_prepared_by_expressive(service, audio_factory, engine, fake_classic,
                                                           fake_model):
    engine.classic_allowed = False
    done = service.create("Bob", [str(audio_factory())], "fr", "classique", clean=False)
    assert done.voice.engine == "classique"  # la voix garde son réglage...
    assert fake_model.analyze_calls == [1] and fake_classic.latent_calls == []  # ...l'expressif la lit
    assert service.engines_in_use() == ["expressif"]


# --------------------------------------------------------------------------- suppression
def test_delete_then_recreate_same_name_starts_from_scratch(service, audio_factory, engine, fake_model):
    first = service.create("Bob", [str(audio_factory("a.mp3"))], "fr", "expressif", clean=False).voice
    (first.folder / "styles" / "angry").mkdir(parents=True)
    service.delete("Bob")
    second = service.create("Bob", [str(audio_factory("b.mp3", seconds=9))], "fr", "expressif",
                            clean=False).voice
    assert second.folder == first.folder and second.created != first.created
    assert second.styles_with_samples() == [] and not (second.folder / "styles").exists()
    assert len(fake_model.analyze_calls) == 2  # analysée de nouveau, rien de l'ancienne


def test_delete_does_not_wait_for_a_sentence(service, audio_factory, engine):
    """Une phrase en cours (verrou du moteur tenu) ne bloque pas la suppression, ni l'interface."""
    service.create("Bob", [str(audio_factory())], "fr", "expressif", clean=False)
    held, release = threading.Event(), threading.Event()

    def sentence():
        with engine.lock:
            held.set()
            release.wait(5)

    t = threading.Thread(target=sentence)
    t.start()
    held.wait(5)
    try:
        service.delete("Bob")
        assert service.library.get("Bob") is None
    finally:
        release.set()
        t.join()


def test_set_engine_forgets_previous_analysis(service, audio_factory, engine, fake_classic):
    service.create("Bob", [str(audio_factory())], "fr", "expressif", clean=False)
    voice = service.set_engine("Bob", "classique")
    service.prepare(voice)
    assert voice.engine == "classique" and len(fake_classic.latent_calls) == 1


# --------------------------------------------------------------------------- nettoyage
def _plain_voice(service, factory, name):
    return service.create(name, [str(factory(f"{name}.wav"))], "fr", "expressif", clean=False).voice


def test_cleaning_without_holding_the_engine(service, noisy_audio, engine, journal):
    """Le séparateur travaille sans le verrou du moteur : les phrases continuent pendant ce temps."""
    _plain_voice(service, noisy_audio, "Bob")
    free = []

    def phrase():
        if engine.lock.acquire(timeout=1):
            engine.lock.release()
            free.append(True)

    def during(src):
        t = threading.Thread(target=phrase)
        t.start()
        t.join()

    service.cleaner.during = during
    cleaned = service.clean(["Bob"])
    assert free == [True] and [v.name for v in cleaned] == ["Bob"] and cleaned[0].cleaned


def test_voice_deleted_while_cleaning_does_not_come_back(service, noisy_audio):
    _plain_voice(service, noisy_audio, "Bob")
    service.cleaner.during = lambda src: service.delete("Bob")
    results = []
    assert service.clean(["Bob"], on_result=lambda *r: results.append(r)) == []
    assert results == [("Bob", None, None)]
    assert service.library.get("Bob") is None and list(service.library.root.iterdir()) == []


def test_sample_replaced_while_cleaning_is_kept(service, noisy_audio, audio_factory):
    voice = _plain_voice(service, noisy_audio, "Bob")
    sample = voice.folder / voice.samples[0]
    replacement = audio_factory("nouveau.wav", seconds=7).read_bytes()

    def during(src):
        sample.write_bytes(replacement)

    service.cleaner.during = during
    service.clean(["Bob"])
    assert sample.read_bytes() == replacement


def test_several_voices_never_cleaned_at_once(service, noisy_audio, journal):
    for name in ("Ana", "Bob", "Cyd"):
        _plain_voice(service, noisy_audio, name)
    threads = [threading.Thread(target=service.clean, args=([n],)) for n in ("Ana", "Bob", "Cyd")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert service.cleaner.most_at_once == 1
    assert sum(step == "libère" for step, _ in journal) == 3
    assert all(v.cleaned for v in service.library.list())


def test_cleaning_failure_keeps_the_voice(service, noisy_audio):
    _plain_voice(service, noisy_audio, "Bob")

    def broken(src):
        raise RuntimeError("séparation impossible")

    service.cleaner.during = broken
    results = []
    assert service.clean(["Bob"], on_result=lambda *r: results.append(r)) == []
    (name, voice, error), = results
    assert voice is None and isinstance(error, RuntimeError)
    assert service.library.get("Bob").cleaned is False  # extraits d'origine, intacts


def test_cleaned_voice_prepared_only_once_engine_ready(service, noisy_audio, engine, journal):
    voice = _plain_voice(service, noisy_audio, "Bob")
    journal.clear()
    engine._model = engine._classic = None
    assert service.prepare_if_engine_ready(voice) and journal == []  # à sa première phrase
    assert service.begin_loading()
    assert not service.begin_loading()  # un seul chargement à la fois
    service.load_engines([])
    assert not service.loading


def test_restore_after_cleaning(service, noisy_audio):
    _plain_voice(service, noisy_audio, "Bob")
    service.clean(["Bob"])
    assert service.library.get("Bob").has_originals()
    voice = service.restore("Bob")
    assert not voice.has_originals() and voice.cleaned is False


# --------------------------------------------------------------------------- extraits d'émotion
def test_emotion_samples_replace_previous_analysis(service, audio_factory, fake_model):
    voice = service.create("Bob", [str(audio_factory())], "fr", "expressif", clean=False).voice
    service.set_emotion_samples("Bob", "angry", [str(audio_factory("colere.wav", seconds=4))])
    service.engine.synthesize("Grr", service.library.get("Bob"), styles=["angry"])
    service.set_emotion_samples("Bob", "angry", [str(audio_factory("colere2.wav", seconds=5))])
    service.engine.synthesize("Grr", service.library.get("Bob"), styles=["angry"])
    assert len(fake_model.emotion_calls) == 2  # le nouvel extrait est bien analysé
    service.remove_emotion_samples("Bob", "angry")
    assert voice.styles_with_samples() == []
