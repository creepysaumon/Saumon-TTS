"""Configuration commune des tests.

- Les données et config.json vont dans un dossier temporaire (jamais les vraies).
- La carte son est simulée (aucun son n'est joué).
- Le modèle de voix est simulé : aucun téléchargement, aucun GPU nécessaire.
"""

import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

# Doit être fait AVANT tout import de saumon_tts.
_TEST_HOME = tempfile.mkdtemp(prefix="saumon-tts-tests-")
os.environ["SAUMON_TTS_HOME"] = _TEST_HOME
os.environ["SAUMON_TTS_NO_UPDATE_CHECK"] = "1"  # aucune requête vers GitHub au lancement de la fenêtre
os.environ["SAUMON_TTS_LANG"] = "fr"  # textes attendus en français, quelle que soit la langue du PC
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402


# --------------------------------------------------------------------------- son simulé
class FakeStream:
    def __init__(self, duration: float):
        self._end = time.monotonic() + duration
        self.stopped = False

    @property
    def active(self) -> bool:
        return not self.stopped and time.monotonic() < self._end


class FakeSoundDevice(types.ModuleType):
    """Remplace le module sounddevice : enregistre ce qui aurait été joué."""

    def __init__(self):
        super().__init__("sounddevice")
        self.played: list[dict] = []
        self.play_seconds = 0.05  # durée simulée de chaque lecture
        self._stream = FakeStream(0)
        self.stops = 0
        self.played_event = threading.Event()
        self.overlaps = 0  # lectures lancées alors qu'une autre jouait encore

    def play(self, audio, samplerate, device=None):
        if self._stream.active:
            self.overlaps += 1
        self.played.append({"audio": np.array(audio), "sr": samplerate, "device": device})
        self._stream = FakeStream(self.play_seconds)
        self.played_event.set()

    def get_stream(self):
        return self._stream

    def stop(self):
        self.stops += 1
        self._stream.stopped = True

    def query_hostapis(self):
        return [{"name": "FakeAPI"}]

    def query_devices(self):
        return [
            {"name": "Micro", "max_output_channels": 0, "hostapi": 0},
            {"name": "Haut-parleurs", "max_output_channels": 2, "hostapi": 0},
            {"name": "Câble virtuel", "max_output_channels": 2, "hostapi": 0},
        ]

    def wait_played(self, n: int, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if len(self.played) >= n:
                return True
            time.sleep(0.01)
        return False


@pytest.fixture(autouse=True)
def fake_sd(monkeypatch):
    fake = FakeSoundDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return fake


# --------------------------------------------------------------------------- modèle simulé
class FakeCond:
    """Imite expressive.VoiceCond."""

    def __init__(self, pitch=120.0, device="cpu"):
        import torch

        self.speaker = torch.ones(1, 256)
        self.gen = {"embedding": torch.ones(1, 192)}
        self.prompts = [torch.full((1, 150), i) for i in range(3)]
        self.pitch = pitch
        self.device = device

    def to(self, device):
        self.device = str(device)
        return self

    def state(self):
        return {"speaker": self.speaker, "gen": self.gen, "prompts": self.prompts, "pitch": self.pitch}


class FakeExpressive:
    """Imite l'API de expressive.ExpressiveModel utilisée par le moteur."""

    def __init__(self, fail_on: str | None = None, pitch: float = 120.0):
        self.analyze_calls: list[int] = []
        self.prompt_calls: list[int] = []
        self.generate_calls: list[dict] = []
        self.fail_on = fail_on
        self.pitch = pitch
        self.device = "cpu"
        self.broken_devices: set[str] = set()  # périphériques où la synthèse échoue

    def to(self, device):
        self.device = str(device)
        return self

    def analyze_voice(self, samples24, prompts=4):
        self.analyze_calls.append(len(samples24))
        return FakeCond(self.pitch)

    def prompt_tokens(self, audio24):
        import torch

        self.prompt_calls.append(int(audio24.size))
        return torch.full((1, 150), 7)

    def actor_cond(self, emotion24, neutral24):
        import torch

        self.prompt_calls.append(int(emotion24.size))
        return (torch.full((1, 150), 7), torch.full((1, 256), 2.0),
                torch.full((1, 150), 3), torch.full((1, 256), 3.0))

    def generate_guided(self, text, language, voice, actor, variant="V2", guidance=3.0,
                        exaggeration=1.0, cfg_weight=0.3, temperature=0.8, rng=None):
        out = self.generate(text, language, voice, prompt=actor[0], exaggeration=exaggeration,
                            cfg_weight=cfg_weight, temperature=temperature)
        self.generate_calls[-1].update(guided=True, variant=variant, guidance=guidance, actor=actor)
        return out

    def speaker_embedding(self, clips24):
        import torch

        return torch.full((1, 256), 2.0)

    def generate(self, text, language, voice, prompt=None, exaggeration=0.5, cfg_weight=0.5,
                 temperature=0.8, speaker=None, rng=None):
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("échec simulé")
        if self.device in self.broken_devices:
            raise NotImplementedError(f"opération absente sur {self.device}")
        self.generate_calls.append({
            "text": text, "language": language, "prompt": prompt, "exaggeration": exaggeration,
            "cfg_weight": cfg_weight, "temperature": temperature, "voice": voice, "speaker": speaker,
        })
        # 0,1 s de signal par tranche de 10 caractères
        n = int(24000 * 0.1 * max(1, len(text) // 10))
        return np.full(n, 0.5, dtype=np.float32)


# Ancien nom, gardé pour les tests qui l'importent
FakeXtts = FakeExpressive


class FakeClassic:
    """Imite classic.ClassicModel (XTTS-v2) : latents dont la valeur = nombre d'extraits."""

    def __init__(self):
        self.latent_calls: list[list[str]] = []
        self.speak_calls: list[dict] = []
        self.device = "cpu"
        self.broken_devices: set[str] = set()

    def to(self, device):
        self.device = str(device)
        return self

    def latents(self, paths):
        import torch

        self.latent_calls.append([str(p) for p in paths])
        # latent de ton : 1 pour la voix, 5 pour un extrait « ému », 2 pour un « neutre »
        name = " ".join(str(p) for p in paths)
        value = 2.0 if "neutral" in name else 5.0 if "emotions" in name or "styles" in name else 1.0
        return torch.full((1, 32, 4), value), torch.full((1, 512, 1), 9.0)

    def speak(self, text, language, gpt, spk, temperature=0.7):
        if self.device in self.broken_devices:
            raise NotImplementedError(f"opération absente sur {self.device}")
        self.speak_calls.append({"text": text, "language": language, "gpt": gpt, "spk": spk,
                                 "temperature": temperature})
        n = int(24000 * 0.1 * max(1, len(text) // 10))
        return np.full(n, 0.25, dtype=np.float32)


@pytest.fixture
def fake_model():
    return FakeExpressive()


@pytest.fixture
def fake_classic():
    return FakeClassic()


@pytest.fixture
def engine(fake_model, fake_classic):
    from saumon_tts.engine import TTSEngine

    eng = TTSEngine("cpu")
    eng._model = fake_model
    eng._classic = fake_classic
    eng.device = "cpu"
    eng._device_ready = True
    return eng


# --------------------------------------------------------------------------- audio de test
def make_audio(path: Path, seconds: float = 8.0, sr: int = 44100, channels: int = 2,
               fmt: str | None = None, silence: float = 0.0, amplitude: float = 0.3) -> Path:
    t = np.arange(int(sr * seconds)) / sr
    sig = (amplitude * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    if silence:
        pad = np.zeros(int(sr * silence), dtype=np.float32)
        sig = np.concatenate([pad, sig, pad])
    data = np.stack([sig] * channels, axis=1) if channels > 1 else sig
    sf.write(str(path), data, sr, format=fmt)
    return path


@pytest.fixture
def audio_factory(tmp_path):
    def factory(name="extrait.mp3", **kwargs):
        fmt = kwargs.pop("fmt", None)
        if fmt is None and name.endswith(".mp3"):
            fmt = "MP3"
        return make_audio(tmp_path / name, fmt=fmt, **kwargs)

    return factory


@pytest.fixture
def library(tmp_path):
    from saumon_tts.voices import VoiceLibrary

    return VoiceLibrary(tmp_path / "voices")


@pytest.fixture
def voice(library, audio_factory):
    """Voix sur le moteur expressif."""
    return library.create("Saumon", [str(audio_factory())], "fr", consent=True, engine="expressif")


@pytest.fixture
def classic_voice(library, audio_factory):
    """Voix sur le moteur classique (celui par défaut)."""
    return library.create("Gadget", [str(audio_factory("gadget.mp3"))], "fr", consent=True)
