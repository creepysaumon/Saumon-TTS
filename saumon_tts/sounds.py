"""Bruitages insérés dans le message : « !tts salut (fart) ça va ».

Les pets sont de vrais enregistrements : ceux fournis avec le logiciel
(saumon_tts/assets/sounds/fart/, domaine public CC0, voir CREDITS.md) et ceux que le
streamer dépose dans config/sounds/fart/. À chaque lecture, un enregistrement est tiré au
hasard et à peine retouché (hauteur, longueur), pour rester naturel.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from .paths import ASSETS_DIR
from .paths import USER_SOUNDS_DIR as _USER_SOUNDS_DIR

log = logging.getLogger(__name__)

MAX_SOUNDS_PER_MESSAGE = 5
BUILTIN_SOUNDS_DIR = ASSETS_DIR / "sounds"
USER_SOUNDS_DIR = _USER_SOUNDS_DIR
for _name in ("fart",):
    (USER_SOUNDS_DIR / _name).mkdir(parents=True, exist_ok=True)

SOUND_ALIASES = {"fart": "fart", "pet": "fart", "prout": "fart", "proute": "fart"}


# --------------------------------------------------------------------------- pet
def _lowpass(x: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    sos = butter(order, min(cutoff, sr * 0.45), btype="lowpass", fs=sr, output="sos")
    return sosfilt(sos, x)


def _bandpass(x: np.ndarray, sr: int, lo: float, hi: float, order: int = 2) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    sos = butter(order, (lo, min(hi, sr * 0.45)), btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, x)


def _smooth_random(rng, n: int, points: int) -> np.ndarray:
    """Courbe aléatoire lisse entre -1 et 1 sur n échantillons."""
    knots = rng.uniform(-1, 1, max(2, points))
    return np.interp(np.linspace(0, len(knots) - 1, n), np.arange(len(knots)), knots)


FART_KINDS = ("classique", "grave", "aigu", "mouillé", "saccadé", "long")


def synth_fart(sr: int = 24000, rng: np.random.Generator | None = None) -> np.ndarray:
    """Pet de synthèse, utilisé seulement si aucun enregistrement n'est disponible."""
    rng = rng or np.random.default_rng()
    kind = rng.choice(FART_KINDS)
    duration = {
        "classique": (0.4, 1.2), "grave": (0.5, 1.6), "aigu": (0.25, 0.9),
        "mouillé": (0.4, 1.3), "saccadé": (0.6, 1.8), "long": (1.6, 3.2),
    }[kind]
    f0_range = {
        "classique": (55, 120), "grave": (28, 60), "aigu": (130, 320),
        "mouillé": (45, 100), "saccadé": (50, 130), "long": (40, 110),
    }[kind]
    dur = float(rng.uniform(*duration))
    n = int(sr * dur)
    t = np.arange(n) / sr

    # Hauteur : valeur de départ, glissement (souvent vers le grave), dérive et tremblement.
    f0 = rng.uniform(*f0_range)
    glide = rng.uniform(-0.6, 0.35)
    curve = f0 * (1 + glide * t / dur) * (1 + 0.25 * _smooth_random(rng, n, int(dur * 8) + 2))
    curve *= 1 + 0.08 * rng.standard_normal(n)  # irrégularité d'une période à l'autre
    curve = np.clip(curve, 18, 500)
    phase = np.cumsum(2 * np.pi * curve / sr)

    # Impulsions : plus l'exposant est grand, plus le son est « claquant ».
    sharp = rng.uniform(1.5, 7.0)
    buzz = np.maximum(0.0, np.sin(phase)) ** sharp
    buzz -= buzz.mean()

    # Souffle (air qui s'échappe), plus présent pour les pets mouillés.
    wet = {"mouillé": rng.uniform(0.5, 0.9)}.get(kind, rng.uniform(0.05, 0.35))
    air = _bandpass(rng.standard_normal(n), sr, rng.uniform(150, 400), rng.uniform(1200, 3500))
    air *= 0.5 + 0.5 * np.maximum(0.0, np.sin(phase * rng.uniform(0.3, 1.0)))
    if kind == "mouillé":  # petites bulles
        bubbles = (rng.random(n) < rng.uniform(15, 40) / sr).astype(float)
        bubbles = _bandpass(bubbles, sr, 300, 2500) * 40
        air += bubbles
    sig = buzz / (np.abs(buzz).max() or 1) + wet * air / (np.abs(air).max() or 1)

    # Enveloppe : attaque, corps qui fluctue, fin qui s'essouffle.
    attack = rng.uniform(0.005, 0.05)
    release = rng.uniform(0.1, 0.4) * dur
    env = np.minimum(1.0, t / attack) * np.minimum(1.0, (dur - t) / release)
    env *= 0.75 + 0.25 * _smooth_random(rng, n, int(dur * 6) + 2)
    if kind == "saccadé" or rng.random() < 0.3:  # se coupe et repart
        gate = np.ones(n)
        pos = int(rng.uniform(0.1, 0.3) * sr)
        while pos < n:
            gap = int(rng.uniform(0.02, 0.12) * sr)
            gate[pos:pos + gap] = 0.05
            pos += gap + int(rng.uniform(0.08, 0.35) * sr)
        env *= _lowpass(gate, sr, 60, 1)
    sig = sig * np.clip(env, 0, None)

    # Résonance (la « caisse ») : passe-bas + une bosse aléatoire.
    sig = _lowpass(sig, sr, rng.uniform(350, 1400), order=2)
    centre = rng.uniform(120, 600)
    sig = sig + rng.uniform(0.3, 1.0) * _bandpass(sig, sr, centre * 0.7, centre * 1.4)

    fade = min(n // 4, int(0.005 * sr))
    if fade:
        sig[:fade] *= np.linspace(0, 1, fade)
        sig[-fade:] *= np.linspace(1, 0, fade)
    peak = float(np.abs(sig).max()) or 1.0
    return (sig / peak * rng.uniform(0.7, 0.95)).astype(np.float32)


# --------------------------------------------------------------------------- enregistrements
_cache: dict[tuple[str, float, int], np.ndarray] = {}
_cache_lock = threading.Lock()


def sample_files(name: str) -> list[Path]:
    """Enregistrements disponibles : ceux du logiciel puis ceux du streamer."""
    from .audio_io import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS

    exts = {f".{e}" for e in AUDIO_EXTENSIONS + VIDEO_EXTENSIONS}
    files: list[Path] = []
    for d in (BUILTIN_SOUNDS_DIR / name, USER_SOUNDS_DIR / name):
        if d.is_dir():
            files += sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts)
    return files


def _load(path: Path, sr: int) -> np.ndarray | None:
    try:
        key = (str(path), path.stat().st_mtime, sr)
    except OSError:
        return None
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    try:
        from .audio_io import load_mono

        audio = load_mono(str(path), sr).astype(np.float32)
        audio = audio[: sr * 8]  # 8 s maximum
    except Exception as exc:
        log.warning("Bruitage illisible (%s) : %s", path.name, exc)
        audio = None
    with _cache_lock:
        _cache[key] = audio
    return audio


def _resample(audio: np.ndarray, factor: float) -> np.ndarray:
    """Change hauteur et vitesse ensemble (comme un disque accéléré). factor > 1 = plus aigu."""
    n = max(2, int(round(audio.size / factor)))
    return np.interp(np.linspace(0, audio.size - 1, n), np.arange(audio.size), audio).astype(np.float32)


def _fade(audio: np.ndarray, sr: int, fade_in: float = 0.004, fade_out: float = 0.03) -> np.ndarray:
    audio = audio.copy()
    a, b = min(audio.size // 4, int(fade_in * sr)), min(audio.size // 3, int(fade_out * sr))
    if a:
        audio[:a] *= np.linspace(0, 1, a)
    if b:
        audio[-b:] *= np.linspace(1, 0, b)
    return audio


def _level(audio: np.ndarray) -> np.ndarray:
    """Volume homogène d'un enregistrement à l'autre, sans écrêter ni saturer."""
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak <= 0:
        return audio
    rms = float(np.sqrt(np.mean(audio ** 2)))
    gain = min(0.9 / peak, 0.22 / rms)  # pic à 0,9 au plus, et pas plus fort que la voix
    return (audio * gain).astype(np.float32)


def _variant(audio: np.ndarray, sr: int, rng) -> np.ndarray:
    """Une version légèrement transformée d'un enregistrement : reste naturelle."""
    out = _resample(audio, float(rng.uniform(0.93, 1.07)))  # à peine plus grave ou aigu
    if out.size > 1.2 * sr and rng.random() < 0.3:  # parfois un peu raccourci, avec une fin douce
        keep = int(out.size * rng.uniform(0.65, 0.9))
        out = _fade(out[:keep], sr, fade_out=0.12)
    return _fade(out, sr)


def fart(sr: int = 24000, rng: np.random.Generator | None = None) -> np.ndarray:
    """Un vrai pet tiré au hasard, à peine transformé : jamais deux pareils, toujours naturel."""
    rng = rng or np.random.default_rng()
    samples = [a for a in (_load(p, sr) for p in sample_files("fart")) if a is not None and a.size > 0]
    if not samples:
        return synth_fart(sr, rng)
    out = _variant(samples[int(rng.integers(len(samples)))], sr, rng)
    if len(samples) > 1 and rng.random() < 0.1:  # de temps en temps, deux d'affilée
        second = _variant(samples[int(rng.integers(len(samples)))], sr, rng)
        out = np.concatenate([out, np.zeros(int(rng.uniform(0.15, 0.4) * sr), np.float32), second])
    return _level(out)


GENERATORS = {"fart": fart}


def make_sound(name: str, sr: int = 24000, rng: np.random.Generator | None = None) -> np.ndarray:
    return GENERATORS[name](sr, rng)
