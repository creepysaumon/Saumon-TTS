"""Bruitages insérés dans le message : « !tts salut (fart) ça va (burp) ».

Les pets et les rots sont de vrais enregistrements : ceux fournis avec le logiciel
(saumon_tts/assets/sounds/<bruitage>/, domaine public CC0, voir CREDITS.md) et ceux que le
streamer dépose dans config/sounds/<bruitage>/. À chaque lecture, un enregistrement qui n'a pas
servi récemment est tiré au hasard et à peine retouché (hauteur et vitesse ensemble, volume,
parfois la longueur), pour rester naturel. De temps en temps, deux ou trois s'enchaînent.

Tous les bruitages passent par le même code, play(). Ce qui les distingue (balises, fréquence et
rythme des séries...) tient dans KINDS : une amélioration de play() profite à tous.

Le placement dans la phrase (silences, volume par rapport à la voix) est dans mix.py.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from .paths import ASSETS_DIR
from .paths import USER_SOUNDS_DIR as _USER_SOUNDS_DIR

log = logging.getLogger(__name__)

MAX_SOUNDS_PER_MESSAGE = 5
BUILTIN_SOUNDS_DIR = ASSETS_DIR / "sounds"
USER_SOUNDS_DIR = _USER_SOUNDS_DIR


# --------------------------------------------------------------------------- pet de synthèse (secours)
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
@dataclass(frozen=True)
class Sample:
    """Un enregistrement chargé, avec ce qu'il faut pour choisir celui qui lui va bien."""

    path: Path
    audio: np.ndarray
    seconds: float
    brightness: float  # centre du spectre, en octaves : deux sons proches se ressemblent

    @property
    def source(self) -> str:
        """Enregistrement d'origine : « freesound_663636_2 » et « ..._3 » viennent de la même prise,
        « voix12-1_... » et « voix12-2_... » de la même personne."""
        m = re.fullmatch(r"(freesound_\d+)_\d+", self.path.stem) or re.match(r"(voix\d+)-\d", self.path.stem)
        return m.group(1) if m else str(self.path)


_cache: dict[tuple[str, float, int], Sample | None] = {}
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


def _load(path: Path, sr: int) -> Sample | None:
    try:
        key = (str(path), path.stat().st_mtime, sr)
    except OSError:
        return None
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    sample = None
    try:
        from .audio_io import load_mono

        audio = load_mono(str(path), sr).astype(np.float32)
        audio = trim(audio[: sr * MAX_SAMPLE_SECONDS], sr)
        if audio.size and np.isfinite(audio).all() and np.abs(audio).max() > 1e-4:
            power = np.abs(np.fft.rfft(audio)) ** 2
            freqs = np.fft.rfftfreq(audio.size, 1 / sr)
            centre = float((power * freqs).sum() / power.sum())
            sample = Sample(path, audio, audio.size / sr, math.log2(max(centre, 20.0)))
    except Exception as exc:
        log.warning("Bruitage illisible (%s) : %s", path.name, exc)
    with _cache_lock:
        _cache[key] = sample
    return sample


# --------------------------------------------------------------------------- outils audio
def envelope(audio: np.ndarray, sr: int, step: float = 0.005) -> np.ndarray:
    """Niveau (RMS) par tranches de step secondes."""
    n = max(1, int(step * sr))
    count = max(1, math.ceil(audio.size / n))
    padded = np.zeros(count * n)
    padded[: audio.size] = audio
    return np.sqrt(np.mean(padded.reshape(count, n) ** 2, axis=1))


def trim(audio: np.ndarray, sr: int, db: float = 50.0, start: bool = True, end: bool = True) -> np.ndarray:
    """Retire les blancs du début et de la fin (db sous le passage le plus fort)."""
    if not audio.size:
        return audio
    step = max(1, int(0.005 * sr))
    env = envelope(audio, sr)
    loud = np.flatnonzero(env > env.max() * 10 ** (-db / 20))
    if not loud.size:
        return audio
    a = max(0, (int(loud[0]) - 1) * step) if start else 0  # marge : 5 ms avant, 20 ms après
    b = min(audio.size, (int(loud[-1]) + 5) * step) if end else audio.size
    return audio[a:b]


def loudness(audio: np.ndarray, sr: int) -> float:
    """Volume perçu en LUFS (pondération K de l'UIT-R BS.1770), sur des blocs de 0,1 s au lieu
    de 0,4 s : beaucoup de bruitages sont plus courts que ça. Les blancs ne comptent pas."""
    from scipy.signal import lfilter

    k = math.tan(math.pi * 1681.974450955533 / sr)
    q, vh = 0.7071752369554196, 10 ** (3.999843853973347 / 20)
    vb, a0 = vh ** 0.4996667741545416, 1 + k / q + k * k
    x = lfilter([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
                [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0], audio.astype(np.float64))
    k, q = math.tan(math.pi * 38.13547087602444 / sr), 0.5003270373238773
    a0 = 1 + k / q + k * k
    x = lfilter([1, -2, 1], [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0], x)
    size, hop = int(0.1 * sr), int(0.025 * sr)
    if x.size < size:
        x = np.pad(x, (0, size - x.size))
    total = np.concatenate([[0.0], np.cumsum(x ** 2)])
    starts = np.arange(0, x.size - size + 1, hop)
    power = np.maximum((total[starts + size] - total[starts]) / size, 0) + 1e-12
    level = -0.691 + 10 * np.log10(power)
    power = power[level > -70]
    if not power.size:
        return -70.0
    level = -0.691 + 10 * np.log10(power)
    gate = -0.691 + 10 * math.log10(power.mean()) - 10
    return float(-0.691 + 10 * math.log10(power[level > gate].mean()))


def to_loudness(audio: np.ndarray, sr: int, target: float) -> np.ndarray:
    """Amène au volume voulu (LUFS), sans jamais dépasser un pic de 0,9 : ni écrêtage ni saturation."""
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak <= 0:
        return audio
    gain = min(10 ** ((target - loudness(audio, sr)) / 20), MAX_PEAK / peak)
    return (audio * gain).astype(np.float32)


def fade(audio: np.ndarray, sr: int, fade_in: float = 0.004, fade_out: float = 0.03) -> np.ndarray:
    audio = np.array(audio, dtype=np.float32)
    a, b = min(audio.size // 4, int(fade_in * sr)), min(audio.size // 3, int(fade_out * sr))
    if a:
        audio[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    if b:
        audio[-b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return audio


def _varispeed(audio: np.ndarray, factor: float, drift: float = 0.0) -> np.ndarray:
    """Hauteur et vitesse ensemble, comme une bande qui tourne plus ou moins vite : aucun
    artefact, contrairement à un étirement numérique. drift : écart entre le début et la fin."""
    from scipy.interpolate import CubicSpline

    if audio.size < 4:
        return audio
    n = max(4, int(round(audio.size / factor)))
    rate = np.linspace(1 - drift / 2, 1 + drift / 2, n)
    pos = np.concatenate([[0.0], np.cumsum(rate[:-1])])
    pos *= (audio.size - 1) / pos[-1]
    return CubicSpline(np.arange(audio.size), audio)(pos).astype(np.float32)


def _dip(audio: np.ndarray, sr: int, lo: float, hi: float) -> int | None:
    """Creux naturel entre deux fractions de la durée (None s'il n'y en a pas) : couper là
    s'entend comme un son plus court, pas comme une coupure."""
    env = envelope(audio, sr, 0.01)
    a, b = int(env.size * lo), int(env.size * hi)
    if b - a < 3:
        return None
    i = a + int(np.argmin(env[a:b]))
    around = np.median(env[max(0, i - 10): i + 11])
    return int((i + 0.5) * 0.01 * sr) if env[i] < 0.5 * around else None


# --------------------------------------------------------------------------- tirage
MAX_SAMPLE_SECONDS = 8  # un enregistrement plus long est coupé
MAX_BURST_SECONDS = 6.0  # rafale complète
MAX_PEAK = 0.9
DEFAULT_LOUDNESS = -16.0  # LUFS : volume habituel des voix de l'appli


class Memory:
    """Derniers enregistrements joués : ils ne ressortent pas tout de suite."""

    def __init__(self):
        self._recent: deque[str] = deque(maxlen=64)
        self._last_source: str | None = None
        self._lock = threading.Lock()

    def _keep_out(self, samples: list[Sample], ease: int = 1) -> set[str]:
        """Les 60 % joués le plus récemment, ou moins : ease divise ce nombre."""
        count = len(samples) * 3 // 5 // ease
        return set(list(self._recent)[-count:]) if count else set()

    def leaders(self, samples: list[Sample], count: int, longest: float) -> tuple[list[Sample], int]:
        """Pour une série de la même personne : enregistrements possibles, d'au plus longest
        secondes, et longueur de la série. Plutôt un double tout frais qu'un triple qui
        reprendrait un son joué récemment ; ([], 1) si personne n'a assez d'enregistrements."""
        short = [s for s in samples if s.seconds <= longest]
        for ease in (1, 2, 4, 8, len(samples) + 1):  # de moins en moins exigeant, puis plus du tout
            with self._lock:
                recent = self._keep_out(samples, ease)
            usable = [s for s in short if str(s.path) not in recent]
            people = Counter(s.source for s in usable)
            for size in range(count, 1, -1):
                found = [s for s in usable if people[s.source] >= size]
                if found:
                    return found, size
        return [], 1

    def pick(self, samples: list[Sample], rng, like: Sample | None = None,
             among: list[Sample] | None = None) -> Sample:
        """Tire un enregistrement au hasard, sauf les 60 % joués le plus récemment.
        like : de préférence la même prise ou un timbre proche (suite d'une série).
        among : seuls choix permis (tous par défaut) ; s'ils ont tous servi récemment, les
        plus anciens."""
        with self._lock:
            keep_out = self._keep_out(samples)
            allowed = samples if among is None else among
            pool = [s for s in allowed if str(s.path) not in keep_out]
            if not pool:
                played = {path: i for i, path in enumerate(self._recent)}
                pool = sorted(allowed, key=lambda s: played.get(str(s.path), -1))[:3]
            if like is not None:
                others = [s for s in pool if s.path != like.path] or pool
                short = [s for s in others if s.seconds <= 1.2] or others
                pool = sorted(short, key=lambda s: (s.source != like.source,
                                                    abs(s.brightness - like.brightness)))[:3]
            else:  # pas deux fois de suite la même prise, si on a le choix
                last = self._last_source
                pool = [s for s in pool if s.source != last] or pool
            chosen = pool[int(rng.integers(len(pool)))]
            self._recent.append(str(chosen.path))
            self._last_source = chosen.source
            return chosen


_memories: dict[str, Memory] = {}  # une par bruitage


def _variant(sample: Sample, sr: int, rng, factor: float) -> np.ndarray:
    """Une version légèrement transformée d'un enregistrement : reste naturelle."""
    audio = sample.audio
    if sample.seconds > 0.7 and rng.random() < 0.3:  # parfois plus court, coupé dans un creux
        cut = _dip(audio, sr, 0.5, 0.9)
        if cut:
            audio = fade(audio[:cut], sr, fade_out=0.03)
    if sample.seconds > 1.2 and rng.random() < 0.15:  # ou qui démarre plus loin
        cut = _dip(audio, sr, 0.1, 0.35)
        if cut:
            audio = audio[cut:]
    out = _varispeed(audio, factor, float(rng.uniform(-0.03, 0.03)))
    return fade(out, sr, float(rng.uniform(0.002, 0.008)), float(rng.uniform(0.015, 0.04)))


def _no_burp(sr: int, rng) -> np.ndarray:
    """Aucun rot de synthèse n'est convaincant : sans enregistrement, un court silence."""
    log.warning("Aucun enregistrement de rot utilisable.")
    return np.zeros(int(0.1 * sr), np.float32)


@dataclass(frozen=True)
class Kind:
    """Ce qui distingue un bruitage des autres."""

    aliases: tuple[str, ...]  # balises reconnues dans le chat
    fallback: Callable  # (sr, rng) : son de secours s'il n'y a aucun enregistrement
    double: float  # fréquence des doubles
    triple: float
    gap: tuple[float, float, float]  # silence dans une série, en secondes : médiane, minimum, maximum
    longest_first: float  # après un son plus long (secondes), une suite casserait la chute
    pitch: float = 0.06  # écart de hauteur et de vitesse permis
    pitch_limit: float = 0.082  # le même, pour la suite d'une série
    same_person: bool = False  # une série réunit toujours des sons de la même personne


KINDS = {
    "fart": Kind(("fart", "pet", "prout", "proute"), synth_fart, double=0.10, triple=0.01,
                 gap=(0.17, 0.07, 0.55), longest_first=1.8),
    # pitch : avec la dérive de _varispeed (1,5 % de chaque côté), une voix bouge de ±7 % au plus.
    "burp": Kind(("burp", "belch", "rot", "roter"), _no_burp, double=0.10, triple=0.02,
                 gap=(0.30, 0.15, 0.60), longest_first=1.5, pitch=0.054, pitch_limit=0.054,
                 same_person=True),
}
SOUND_ALIASES = {alias: name for name, kind in KINDS.items() for alias in kind.aliases}
for _name in KINDS:
    (USER_SOUNDS_DIR / _name).mkdir(parents=True, exist_ok=True)


def play(
    name: str, sr: int = 24000, rng: np.random.Generator | None = None, *,
    target: float = DEFAULT_LOUDNESS, extra: int = 2, memory: Memory | None = None,
) -> np.ndarray:
    """Un enregistrement de ce bruitage tiré au hasard, à peine transformé, parfois suivi d'un
    ou deux autres.

    target : volume voulu, en LUFS. extra : sons supplémentaires permis à la suite.
    """
    kind = KINDS[name]
    rng = rng or np.random.default_rng()
    memory = memory or _memories.setdefault(name, Memory())
    samples = [s for s in (_load(p, sr) for p in sample_files(name)) if s is not None]
    if not samples:
        return to_loudness(kind.fallback(sr, rng), sr, target)
    draw = rng.random()
    count = min(1 + extra, 3 if draw < kind.triple else 2 if draw < kind.triple + kind.double else 1)
    among = None
    if count > 1 and kind.same_person:
        among, count = memory.leaders(samples, count, kind.longest_first)
    target += float(rng.uniform(-1.5, 1.5))
    first = memory.pick(samples, rng, among=among or None)
    factor = float(rng.uniform(1 - kind.pitch, 1 + kind.pitch))  # à peine plus grave ou aigu
    parts = [to_loudness(_variant(first, sr, rng, factor), sr, target)]
    if len(samples) < 2 or first.seconds > kind.longest_first:
        count = 1
    median, shortest, longest = kind.gap
    gap, sample = 0.0, first
    for _ in range(count - 1):
        previous, gap = gap, 0.0
        while not gap or abs(gap - previous) < 0.2 * previous:  # jamais un rythme régulier
            gap = float(np.clip(rng.lognormal(math.log(median), 0.5), shortest, longest))
        target -= float(rng.uniform(0.5, 3.0))  # la suite est un peu moins forte
        if among is not None:
            among = [s for s in among if s.source == first.source and s.path != sample.path]
        sample = memory.pick(samples, rng, like=first, among=among)
        near = float(np.clip(factor * rng.uniform(0.98, 1.02), 1 - kind.pitch_limit, 1 + kind.pitch_limit))
        audio = _variant(sample, sr, rng, near)
        if sum(p.size for p in parts) + audio.size > (MAX_BURST_SECONDS - gap) * sr:
            break
        parts += [np.zeros(int(gap * sr), np.float32), to_loudness(audio, sr, target)]
    return np.concatenate(parts)


fart = partial(play, "fart")
burp = partial(play, "burp")
GENERATORS = {name: partial(play, name) for name in KINDS}


def make_sound(name: str, sr: int = 24000, rng: np.random.Generator | None = None, **options) -> np.ndarray:
    return GENERATORS[name](sr, rng, **options)
