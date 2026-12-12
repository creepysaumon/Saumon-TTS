"""Bruitages insérés dans le message : « !tts salut (fart) ça va ».

Les sons sont fabriqués à la volée (aucun fichier audio fourni) : chacun est différent.
"""

from __future__ import annotations

import numpy as np

MAX_SOUNDS_PER_MESSAGE = 5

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


def fart(sr: int = 24000, rng: np.random.Generator | None = None) -> np.ndarray:
    """Un pet de synthèse : vibration irrégulière + souffle, filtrée. Jamais deux pareils."""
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


GENERATORS = {"fart": fart}


def make_sound(name: str, sr: int = 24000, rng: np.random.Generator | None = None) -> np.ndarray:
    return GENERATORS[name](sr, rng)
