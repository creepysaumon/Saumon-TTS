"""Moteur « Léger » : Qwen3-TTS 0.6B (Alibaba, licence Apache 2.0), version compressée Q8_0.

Il tourne dans un programme à part, llama-server (projet llama.cpp, licence MIT), fourni tout
compilé par ses auteurs : rien à installer, et il marche avec les cartes NVIDIA, AMD et Intel
(Vulkan), Apple (Metal) ou sur le processeur. L'appli lui parle en local, sur 127.0.0.1.

Le modèle n'a pas de consigne d'émotion : pour une émotion, il imite l'extrait où la voix la
joue elle-même, s'il y en a un ; sinon il garde la voix normale.
"""

from __future__ import annotations

import atexit
import base64
import io
import json
import logging
import os
import platform
import re
import secrets
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .accel import CardRetry
from .download import DownloadError, fetch
from .errors import explain
from .i18n import tr
from .paths import DATA_DIR, MODELS_DIR, retry
from .voices import remove_tree

log = logging.getLogger(__name__)

SR = 24000          # extraits des voix et son produit
REF_SECONDS = 15    # passage imité
FRAMES_PER_SECOND = 12.5
MUTE_LEVEL = 0.005  # -46 dB : aucune tranche plus forte = aucune parole
# Mémoire graphique, mesurée sur RTX 5080 (voir DEVELOPPEMENT.md) : 0,8 Go au lieu de 5.
CONTEXT = 2048      # une phrase de 250 caractères et son garde-fou en demandent environ 1000
UBATCH = 64         # tampon de calcul : 77 Mo au lieu de 617 avec la valeur du serveur (512)
MAX_THREADS = 8     # au-delà, pas plus rapide : autant laisser le processeur au jeu
START_TIMEOUT = 120
RETRY_TIMEOUT = 30  # nouvel essai de la carte, pendant que des messages attendent
SPEAK_TIMEOUT = 300
# Tirage plus sage que celui du serveur (0.8 / 40 / 0.95) : la voix s'envole moins dans les aigus.
SAMPLING = {"temperature": 0.6, "top_k": 30, "top_p": 0.85, "repeat_penalty": 1.05}

MODEL_DIR = MODELS_DIR / "qwen3tts"
MODEL_URL = ("https://huggingface.co/mradermacher/Qwen3-TTS-12Hz-0.6B-Base-GGUF/resolve/"
             "0762b31e9cd99274d49dca4e895bd81863134f08/")
MODEL_FILE = "Qwen3-TTS-12Hz-0.6B-Base.Q8_0.gguf"
OLD_MODEL_FILES = ("Qwen3-TTS-12Hz-0.6B-Base.Q5_K_M.gguf",)  # effacés une fois le nouveau modèle là
CODEC_FILE = "Qwen3-TTS-12Hz-0.6B-Base.mmproj-Q8_0.gguf"  # analyse de la voix et fabrication du son
MODEL_FILES = {
    MODEL_FILE: "59b28b4ab6a1c4e24e6701fc871a427c1fb3e8333f0ed5cebec3bb67a699ae8e",
    CODEC_FILE: "202c1fbf3a0f00b7586ca45b8328d696cc6cd980c3798979eaa4fefe8efd8320",
}

MODEL_SIZES = {MODEL_FILE: 646211264, CODEC_FILE: 401129632}

RUNTIME_VERSION = "b13171"
RUNTIME_LIST = "fichiers.json"  # fichiers utiles et leur taille, écrit à l'installation
_installed_at = float("-inf")
RUNTIME_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_VERSION}/"
# (système, processeur) -> (archive officielle, empreinte SHA-256)
RUNTIMES = {
    ("win32", "x64"): (f"llama-{RUNTIME_VERSION}-bin-win-vulkan-x64.zip",
                       "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd"),
    ("linux", "x64"): (f"llama-{RUNTIME_VERSION}-bin-ubuntu-vulkan-x64.tar.gz",
                       "40233e459624654c2d05cc4e43df51c3072be4ac255e3d83e69380fe1a2708b0"),
    ("linux", "arm64"): (f"llama-{RUNTIME_VERSION}-bin-ubuntu-vulkan-arm64.tar.gz",
                         "ca976ee4314b0555021d4592864b46f0529731bb13defbcd88d3b035d03c139f"),
    ("darwin", "arm64"): (f"llama-{RUNTIME_VERSION}-bin-macos-arm64.tar.gz",
                          "2aabc6be47f7287c30c734c6af2118a765b8e1db17bde84af3a34c134561d84b"),
    ("darwin", "x64"): (f"llama-{RUNTIME_VERSION}-bin-macos-x64.tar.gz",
                        "bae9cd399cb4d676a85c736edbc7c0ef4e186a5be615efd0b8d17bdaaff04b86"),
}

LANGUAGES = ("fr", "en", "es", "de", "it", "pt", "ru", "zh", "ja", "ko")


# Cartes NVIDIA : avec cette accélération, le pilote réserve d'un coup 2 Go de plus après quelques
# phrases, et ne les rend jamais. Sans elle, la vitesse mesurée est la même. Sans effet ailleurs.
# Attention : sans elle, le codec ne doit PAS tourner sur la carte (Vulkan) : il sort du son cassé,
# sans erreur (llama.cpp b13171).
SERVER_ENV = {"GGML_VK_DISABLE_COOPMAT2": "1"}


def threads() -> int:
    """Fils de calcul du codec : la moitié des processeurs logiques, entre 2 et MAX_THREADS."""
    return min(MAX_THREADS, max(2, (os.cpu_count() or 4) // 2))


class LightError(RuntimeError):
    """Panne du moteur léger, processeur compris : les autres moteurs ne sont pas concernés."""


class NotTheCard(LightError):
    """Panne où la carte graphique n'est pour rien : programme introuvable ou bloqué, demande refusée."""


def light_language(code: str | None) -> str:
    """Code de langue du modèle ; une langue qu'il ne parle pas passe en anglais."""
    code = (code or "fr").lower().split("-")[0]
    return code if code in LANGUAGES else "en"


def clean_text(text: str) -> str:
    """Retire les balises internes du modèle (« <|im_end|> »...) tapées dans le chat."""
    return re.sub(r"\s+", " ", re.sub(r"<\|.*?\|>", " ", text)).strip()


# --------------------------------------------------------------------------- téléchargements
def _download(url: str, dest: Path, sha256: str) -> None:
    fetch(url, dest, sha256, MODEL_SIZES.get(dest.name, 0))


def _server_name() -> str:
    return "llama-server.exe" if sys.platform == "win32" else "llama-server"


def _find_server(folder: Path) -> Path | None:
    return next(iter(sorted(folder.rglob(_server_name()))), None) if folder.is_dir() else None


def _useful(name: str) -> bool:
    """Fichier nécessaire au serveur. L'archive contient aussi des outils que l'appli ne lance jamais :
    si un antivirus en retire un, rien à réparer."""
    if name == _server_name():
        return True
    library = re.search(r"\.(dll|dylib|so)\b", name)
    return bool(library) and "rpc" not in name and ("-impl" not in name or "llama-server" in name)


def _runtime_files(folder: Path) -> dict[str, int]:
    return {p.relative_to(folder).as_posix(): p.stat().st_size
            for p in folder.rglob("*") if p.is_file() and _useful(p.name)}


def _runtime(folder: Path) -> Path | None:
    """Le serveur, si rien ne manque depuis son installation (antivirus, copie interrompue...)."""
    server = _find_server(folder)
    if server is None:
        return None
    try:
        expected = json.loads((folder / RUNTIME_LIST).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # installé par une version précédente
        return server if sys.platform != "win32" or len(_runtime_files(folder)) >= 10 else None
    now = _runtime_files(folder)
    return server if all(now.get(name) == size for name, size in expected.items()) else None


def installed() -> bool:
    """Programme et modèle présents et complets."""
    return (_runtime(MODEL_DIR / f"llama-{RUNTIME_VERSION}") is not None
            and all(_model_ok(MODEL_DIR / name) for name in MODEL_FILES))


def _model_ok(path: Path) -> bool:
    return path.is_file() and path.stat().st_size == MODEL_SIZES[path.name]


def _blocked(folder: Path) -> DownloadError:
    return DownloadError(tr(
        "Un fichier du moteur léger disparaît dès qu'il est installé : ton antivirus le bloque sans doute. "
        "Ajoute ce dossier à ses exclusions, puis réessaie : {path}", path=folder))


def ensure_runtime_downloaded() -> Path:
    """Le programme llama-server (~40 Mo), pris sur la page officielle de llama.cpp. Réinstallé s'il
    en manque un morceau."""
    global _installed_at
    folder = MODEL_DIR / f"llama-{RUNTIME_VERSION}"
    found = _runtime(folder)
    if found:
        return found
    if time.monotonic() - _installed_at < 600:  # ne pas le retélécharger à chaque message
        raise _blocked(folder)
    machine = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    if (sys.platform, machine) not in RUNTIMES:
        raise RuntimeError(f"llama.cpp : {sys.platform} {machine} ?")
    name, sha256 = RUNTIMES[sys.platform, machine]
    archive = MODEL_DIR / name
    log.info("Téléchargement de llama.cpp %s...", RUNTIME_VERSION)
    _download(RUNTIME_URL + name, archive, sha256)
    tmp = folder.with_name(folder.name + ".tmp")
    remove_tree(tmp)
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
                expected = {i.filename: i.file_size for i in z.infolist() if _useful(Path(i.filename).name)}
        else:
            with tarfile.open(archive) as t:
                t.extractall(tmp, filter="data")
                expected = {m.name.removeprefix("./"): m.size for m in t if m.isfile() and _useful(Path(m.name).name)}
        (tmp / RUNTIME_LIST).write_text(json.dumps(expected), encoding="utf-8")
        remove_tree(folder)
        retry(lambda: tmp.replace(folder))  # en dernier : un dossier présent est un dossier complet
    except OSError as exc:
        if getattr(exc, "winerror", None) in (225, 226):  # « le fichier contient un virus »
            raise _blocked(folder) from exc
        raise DownloadError(f"llama.cpp : {explain(exc)}") from exc
    _installed_at = time.monotonic()
    archive.unlink(missing_ok=True)
    found = _runtime(folder)
    if found is None:
        raise _blocked(folder)
    return found


def ensure_model_downloaded() -> Path:
    """Télécharge le modèle (~1 Go) dans data/models/qwen3tts s'il n'y est pas déjà."""
    for name, sha256 in MODEL_FILES.items():
        if not _model_ok(MODEL_DIR / name):
            log.info("Téléchargement du moteur léger : %s...", name)
            _download(MODEL_URL + name, MODEL_DIR / name, sha256)
    for name in OLD_MODEL_FILES:
        try:
            (MODEL_DIR / name).unlink(missing_ok=True)
        except OSError as exc:  # encore ouvert : il partira au prochain lancement
            log.warning("Ancien modèle léger non supprimé : %s", exc)
    return MODEL_DIR


# --------------------------------------------------------------------------- voix
def calm_window(audio: np.ndarray) -> int:
    """Début du passage le plus posé : beaucoup de parole, peu d'écarts, à la hauteur habituelle."""
    from .expressive import median_pitch, window_scores

    scored = window_scores(audio, SR, REF_SECONDS)
    good = [w for w in scored if w[1] >= 0.55] or [max(scored, key=lambda w: w[1])]
    usual = median_pitch(audio, SR)

    def agitation(window) -> float:
        start, speech, liveliness = window
        pitch = median_pitch(audio[start: start + REF_SECONDS * SR], SR)
        away = abs(12 * np.log2(pitch / usual)) if pitch and usual else 0.0  # demi-tons
        return liveliness + away - 2.0 * speech

    return min(good, key=agitation)[0]


def reference(samples24: list[np.ndarray], calm: bool = True) -> bytes:
    """Extrait imité (wav) : 15 s posées, ou les plus vivantes pour un extrait d'émotion."""
    import soundfile as sf

    from .expressive import pick_windows

    samples24 = [s.astype(np.float32) for s in samples24 if s.size]
    if not samples24:
        raise ValueError("aucun extrait")
    whole = np.concatenate(samples24)
    start = calm_window(whole) if calm else pick_windows(whole, SR, REF_SECONDS, 1)[0]
    out = io.BytesIO()
    sf.write(out, whole[start: start + REF_SECONDS * SR], SR, format="WAV", subtype="PCM_16")
    return out.getvalue()


def _die_with_us(process: subprocess.Popen):
    """Windows : le serveur s'arrête avec l'appli, même si elle plante. Retourne un objet à garder."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                    ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("io", ctypes.c_uint64 * 6), ("m", ctypes.c_size_t * 4)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    kernel32.AssignProcessToJobObject(job, int(process._handle))
    return job


# --------------------------------------------------------------------------- phrases ratées
def _sound(wav: np.ndarray, ratio: float = 0.01) -> np.ndarray:
    """Tranches de 10 ms où il y a du son : au moins `ratio` fois la plus forte (0.01 = -40 dB)."""
    hop = SR // 100
    n = wav.size // hop
    rms = np.sqrt(np.mean(wav[: n * hop].reshape(n, hop) ** 2, axis=1)) if n else np.zeros(0)
    if not n or rms.max() < MUTE_LEVEL:
        return np.zeros(n, dtype=bool)
    return rms > ratio * rms.max()


def is_mute(wav: np.ndarray) -> bool:
    return wav.size >= SR // 100 and not _sound(wav).any()


def take_problem(wav: np.ndarray, limit: float) -> str | None:
    """« muette », « sans fin » (arrêtée par le garde-fou de `limit` secondes), ou None."""
    if is_mute(wav):
        return "muette"
    return "sans fin" if wav.size / SR > limit - 0.2 else None


def cut_gaps(wav: np.ndarray) -> np.ndarray:
    """Phrase sans fin : ramène à 0,6 s les blancs de plusieurs secondes qu'elle contient."""
    hop = SR // 100
    near = np.convolve(_sound(wav, 0.03), np.ones(61), "same") > 0.5  # à moins de 0,3 s de la voix
    return wav[: near.size * hop][np.repeat(near, hop)]


def longest(text: str) -> float:
    """Durée (s) qu'une phrase ne dépasse jamais, même dite lentement : 5 s + 4 fois le débit normal."""
    return 5 + len(text) * 4 / 15


def good_take(ask, limit: float, tidy=lambda wav: wav) -> np.ndarray:
    """Un modèle rate parfois une phrase (muette, ou sans fin) : on la redemande une seule fois.

    ask() -> son, arrêté au plus tard à `limit` secondes ; tidy : retouche d'une phrase réussie."""
    first = ask()
    if not (problem := take_problem(first, limit)):
        return tidy(first)
    log.info("Phrase %s, nouvel essai.", problem)
    second = ask()
    if not take_problem(second, limit):
        return tidy(second)
    # Deux essais ratés : le plus court des deux qui parlent, sans ses longs blancs.
    takes = [trim_silence(cut_gaps(w)) for w in (second, first) if not is_mute(w)]
    return min(takes, key=len, default=second[:0])


def trim_silence(wav: np.ndarray) -> np.ndarray:
    """Retire le silence avant et après la voix, avec une marge pour ne couper aucun son.

    `faint` (-40 dB) voit les « s », « f » et « ch » faibles, mais aussi le souffle de certaines
    voix. D'où `clear` (-30 dB) : une consonne dure moins de 0,3 s, le souffle au-delà est retiré.
    """
    faint, clear = np.flatnonzero(_sound(wav)), np.flatnonzero(_sound(wav, 0.03))
    if not clear.size:
        return wav
    hop = SR // 100
    start = max(0, faint[0] - 8, clear[0] - 30) * hop
    end = min(wav.size, min(faint[-1] + 15, clear[-1] + 40) * hop)
    if start == 0 and end == wav.size:
        return wav
    out = wav[start:end].copy()
    fade = min(hop, out.size)  # 10 ms, dans la marge : pas de « clic »
    if start:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    if end < wav.size:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


# --------------------------------------------------------------------------- modèle
class LightModel:
    """Démarre llama-server et lui demande les phrases. Repasse sur le processeur si la carte échoue."""

    def __init__(self, server: Path, model_dir: Path, cpu: bool = False):
        self.server, self.model_dir, self.cpu = Path(server), Path(model_dir), cpu
        self.retry = CardRetry()  # quand réessayer la carte, une fois sur le processeur
        self._process: subprocess.Popen | None = None
        self._job = None
        atexit.register(self.close)
        try:
            self._start()
        except NotTheCard:
            raise
        except Exception as exc:
            self._use_cpu(exc)

    def try_card(self) -> None:
        """Après une panne ou une carte pleine : redémarre sur la carte (processeur si elle échoue)."""
        self.cpu = False
        try:
            self._start(RETRY_TIMEOUT)
            log.info("Moteur léger : de retour sur la carte graphique.")
        except NotTheCard:
            raise
        except Exception as exc:
            self._use_cpu(exc)

    def command(self, port: int) -> list[str]:
        cmd = [str(self.server), "-m", str(self.model_dir / MODEL_FILE), "-mm", str(self.model_dir / CODEC_FILE),
               "--host", "127.0.0.1", "--port", str(port), "-c", str(CONTEXT), "-b", "512", "-ub", str(UBATCH),
               "-t", str(threads()), "-np", "1", "--fit", "off", "--cache-ram", "0", "--no-ui"]
        if self.cpu:
            return cmd + ["--device", "none", "-ngl", "0", "--no-mmproj-offload"]
        cmd += ["-ngl", "all"]
        # Le codec (analyse de la voix, fabrication du son) prendrait 1,3 Go de plus sur la carte : il
        # tourne sur le processeur. Pas sur Mac, où la carte et le processeur partagent leur mémoire.
        return cmd if sys.platform == "darwin" else cmd + ["--no-mmproj-offload"]

    def _start(self, timeout: float = START_TIMEOUT) -> None:
        self.close()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self._key = secrets.token_hex(16)  # seule l'appli peut parler au serveur
        self._url = f"http://127.0.0.1:{port}"
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        try:
            with open(DATA_DIR / "moteur-leger.log", "wb") as out:
                self._process = subprocess.Popen(
                    self.command(port), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    cwd=str(self.server.parent), env={**os.environ, **SERVER_ENV, "LLAMA_API_KEY": self._key}, **flags)
        except OSError as exc:  # effacé ou bloqué, souvent par un antivirus
            raise NotTheCard(f"{self.server.name} : {exc}") from exc
        self._job = _die_with_us(self._process)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._process.poll() is not None:
                raise LightError(f"llama-server : code {self._process.returncode}, voir data/moteur-leger.log")
            try:
                with urllib.request.urlopen(self._url + "/health", timeout=2):
                    return
            except (OSError, urllib.error.URLError):
                time.sleep(0.1)
        raise LightError("llama-server ne répond pas, voir data/moteur-leger.log")

    def _use_cpu(self, exc: Exception) -> None:
        self.close()
        if self.cpu:
            raise LightError(str(exc)) from exc
        log.warning("Moteur léger : échec sur la carte graphique (%s), passage sur le processeur.", exc)
        self.cpu = True
        self.retry.failed()
        try:
            self._start()
        except Exception as again:
            self.close()
            raise LightError(str(again)) from again

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(5)  # sinon il reste un processus zombie (macOS, Linux)
                except subprocess.TimeoutExpired:
                    log.warning("llama-server ne s'arrête pas (pid %s)", process.pid)

    def _request(self, body: dict) -> np.ndarray:
        request = urllib.request.Request(
            self._url + "/tts", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        try:
            with urllib.request.urlopen(request, timeout=SPEAK_TIMEOUT) as answer:
                return np.frombuffer(answer.read(), dtype="<f4").astype(np.float32)
        except urllib.error.HTTPError as exc:
            kind = NotTheCard if exc.code < 500 else LightError
            raise kind(f"{exc} {exc.read()[:300].decode('utf-8', 'replace')}") from exc

    def speak(self, text: str, language: str | None, ref: bytes) -> np.ndarray:
        """Une phrase -> signal float32 à 24 kHz, avec la voix de l'extrait `ref` (wav)."""
        text = clean_text(text)
        if not text:
            return np.zeros(0, dtype=np.float32)
        body = {"input": text, "lang": light_language(language), "response_format": "pcm", **SAMPLING,
                "speaker_ref_b64": base64.b64encode(ref).decode(),
                "n_predict": int(FRAMES_PER_SECOND * longest(text))}  # si le modèle ne s'arrête pas tout seul
        try:
            if self._process is None or self._process.poll() is not None:
                self._start()  # le serveur s'est arrêté entre deux messages
            wav = self._good_take(body)
            if not self.cpu:
                self.retry.worked()
            return wav
        except NotTheCard:
            raise
        except Exception as exc:
            self._use_cpu(exc)
            try:
                return self._good_take(body)
            except Exception as again:
                raise LightError(str(again)) from again

    def _good_take(self, body: dict) -> np.ndarray:
        return good_take(lambda: self._request(body), body["n_predict"] / FRAMES_PER_SECOND, trim_silence)
