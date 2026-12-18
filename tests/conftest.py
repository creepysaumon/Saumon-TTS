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


class FakeOutputStream:
    """Flux audio à fonction de rappel (lecture progressive) : la « carte » demande du son au
    rythme de l'horloge, `speed` fois plus vite que le temps réel, et garde ce qu'elle reçoit
    dans played[-1]["audio"]."""

    def __init__(self, owner, samplerate=None, channels=1, dtype="float32", device=None, callback=None, **_):
        if owner.refuse_streams:
            owner.refuse_streams -= 1
            raise OSError("sortie débranchée")
        self.owner, self.callback = owner, callback
        self.entry = {"audio": np.zeros(0, dtype=np.float32), "sr": samplerate, "device": device, "stream": True}
        self.active = False
        self.closed = self.aborted = False
        self._thread = None
        owner.opened.append(self)
        owner.most_open = max(owner.most_open, len(owner.still_open()))

    def _run(self):
        last, owed = time.monotonic(), 0.0
        while self.active:
            time.sleep(0.002)
            now = time.monotonic()
            owed += (now - last) * (self.entry["sr"] or 48000) * self.owner.speed
            last = now
            frames = int(owed)
            if self.owner.frozen or not frames:
                continue
            owed -= frames
            out = np.zeros((frames, 1), dtype=np.float32)
            self.callback(out, frames, None, None)
            self.entry["audio"] = np.concatenate([self.entry["audio"], out[:, 0]])

    def start(self):
        if self.owner._stream.active or any(s.active for s in self.owner.streams):
            self.owner.overlaps += 1
        self.owner.played.append(self.entry)
        self.owner.streams.append(self)
        self.active = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.owner.played_event.set()

    def stop(self):
        self.active = False
        if self._thread:
            self._thread.join()

    def abort(self):
        self.aborted = True
        self.owner.stops += 1
        self.stop()

    def close(self):
        self.stop()
        self.closed = True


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

        self.outputs = ["Haut-parleurs", "Câble virtuel"]  # vues par PortAudio
        self.plugged: list[str] | None = None  # vraiment branchées : vues après une relecture
        self.restarts = 0
        self.streams: list[FakeOutputStream] = []  # flux de la lecture progressive
        self.speed = 50.0  # lecture progressive : vitesse de la « carte » par rapport au temps réel
        self.frozen = False  # la carte ne demande plus rien (sortie bloquée)
        self.refuse_streams = 0  # ouvertures de flux qui échouent
        self.opened: list[FakeOutputStream] = []  # tous les flux ouverts, démarrés ou non
        self.most_open = 0  # flux ouverts en même temps, au plus

    def still_open(self) -> list:
        """Flux ouverts et pas encore fermés : ressources audio encore tenues."""
        return [s for s in self.opened if not s.closed]

    def OutputStream(self, *args, **kwargs):
        return FakeOutputStream(self, *args, **kwargs)

    def _terminate(self):
        self.restarts += 1
        self.outputs = self.plugged or self.outputs

    def _initialize(self):
        pass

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
            *({"name": n, "max_output_channels": 2, "hostapi": 0} for n in self.outputs),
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
    yield fake
    # Une sortie gardée ouverte en fin de test jouerait du silence (et le garderait en mémoire)
    # jusqu'à la fin de la session de tests : la carte simulée est arrêtée.
    for stream in fake.opened:
        stream.stop()


# --------------------------------------------------------------------------- modèle simulé
class FakeExpressive:
    """Imite l'API de expressive.ExpressiveModel utilisée par le moteur."""

    def __init__(self, fail_on: str | None = None):
        self.analyze_calls: list[int] = []
        self.emotion_calls: list[int] = []
        self.generate_calls: list[dict] = []
        self.fail_on = fail_on
        self.device = "cpu"
        self.broken_devices: set[str] = set()  # périphériques où la synthèse échoue

    def to(self, device):
        self.device = str(device)
        return self

    def analyze_voice(self, samples24):
        import torch
        from saumon_tts.expressive import VoiceCond

        self.analyze_calls.append(len(samples24))
        return VoiceCond(torch.zeros(5, 4, 64))

    def emotion_voice(self, emotion24, samples24):
        import torch
        from saumon_tts.expressive import VoiceCond

        self.emotion_calls.append(int(emotion24.size))
        return VoiceCond(torch.ones(5, 4, 64))

    def generate(self, text, voice, instruction=""):
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("échec simulé")
        if self.device in self.broken_devices:
            raise NotImplementedError(f"opération absente sur {self.device}")
        self.generate_calls.append({"text": text, "voice": voice, "instruction": instruction})
        # 0,1 s de signal par tranche de 10 caractères
        n = int(48000 * 0.1 * max(1, len(text) // 10))
        return np.full(n, 0.5, dtype=np.float32)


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


class FakeLight:
    """Imite light.LightModel (Qwen3-TTS dans llama-server)."""

    def __init__(self):
        from saumon_tts.accel import CardRetry

        self.calls: list[dict] = []
        self.cpu = self.closed = False
        self.retry = CardRetry()

    def try_card(self):
        self.cpu = False

    def speak(self, text, language, ref):
        self.calls.append({"text": text, "language": language, "ref": ref})
        return np.full(int(24000 * 0.1 * max(1, len(text) // 10)), 0.4, dtype=np.float32)

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fake_light(monkeypatch):
    """Aucun test ne télécharge ni ne lance le vrai moteur léger."""
    from saumon_tts import light

    fake = FakeLight()
    monkeypatch.setattr(light, "ensure_runtime_downloaded", lambda: Path("llama-server"))
    monkeypatch.setattr(light, "ensure_model_downloaded", lambda: Path("modele"))
    monkeypatch.setattr(light, "installed", lambda: True)
    fake.real = light.LightModel
    monkeypatch.setattr(light, "LightModel", lambda *a, **k: fake)
    return fake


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
def light_voice(library, audio_factory):
    """Voix sur le moteur léger."""
    return library.create("Plume", [str(audio_factory("plume.mp3"))], "fr", consent=True, engine="leger")


@pytest.fixture
def classic_voice(library, audio_factory):
    """Voix sur le moteur classique ."""
    return library.create("Gadget", [str(audio_factory("gadget.mp3"))], "fr", consent=True, engine="classique")


# --------------------------------------------------------------------------- séparateur simulé
class FakeSeparator:
    """Imite separator.Separator : la « musique » est tout ce qui dépasse 1 kHz."""

    made: list[str] = []       # périphériques demandés
    broken: set[str] = set()   # périphériques où la séparation échoue

    def __init__(self, device):
        self.device = device
        FakeSeparator.made.append(device)

    def voice(self, audio, sr):
        if self.device in FakeSeparator.broken:
            raise RuntimeError("séparation impossible")
        spec = np.fft.rfft(audio)
        spec[np.fft.rfftfreq(audio.size, 1 / sr) > 1000] = 0
        return np.fft.irfft(spec, audio.size).astype(np.float32)


@pytest.fixture(autouse=True)
def fake_separator(monkeypatch):
    """Aucun test ne télécharge ni ne charge le vrai séparateur."""
    module = types.ModuleType("saumon_tts.separator")
    module.Separator = FakeSeparator
    monkeypatch.setitem(sys.modules, "saumon_tts.separator", module)
    FakeSeparator.made, FakeSeparator.broken = [], set()
    return FakeSeparator


@pytest.fixture
def noisy_audio(tmp_path):
    """Voix (220 Hz) avec une « musique » (3 kHz) par-dessus."""
    def factory(name="bruit.wav", seconds=8.0, music=0.2):
        t = np.arange(int(44100 * seconds)) / 44100
        sf.write(str(tmp_path / name), (0.3 * np.sin(2 * np.pi * 220 * t)
                                       + music * np.sin(2 * np.pi * 3000 * t)).astype(np.float32), 44100)
        return tmp_path / name
    return factory
