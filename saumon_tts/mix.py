"""Montage d'un message : la voix, les bruitages « (fart) » et les silences entre les deux.

Les réglages (vitesse, émotions) sont pour la voix. Un bruitage garde son allure naturelle :
il ne reçoit que les effets sonores demandés dans le message ((echo), (demon)...).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import sounds
from . import styles as styles_mod

# Silences (secondes) autour d'un bruitage, tirés au hasard : une attente toujours identique s'entend.
BEFORE_SOUND = (0.08, 0.18)     # la parole est coupée par le pet
AFTER_SOUND = (0.22, 0.40)      # un temps de réaction avant de reprendre
BETWEEN_SOUNDS = (0.10, 0.45)
SPEECH_RANGE = (-22.0, -13.0)   # LUFS : volume de voix suivi par le bruitage
VOICE_TRIM_DB = 45.0            # blanc laissé par le moteur de voix avant ou après ses phrases


@dataclass(frozen=True)
class Sound:
    """Bruitage demandé à cet endroit du message."""

    name: str


def is_voice(part) -> bool:
    """Vraie voix (pas un silence ni un son vide)."""
    return isinstance(part, np.ndarray) and part.size > 0 and bool(part.any())


def _levels(parts: list, sr: int) -> list[float]:
    """Volume voulu pour chaque bruitage : celui de la phrase d'avant, sinon de celle d'après.
    Seules les phrases voisines d'un bruitage sont mesurées."""
    voices = [i for i, p in enumerate(parts) if is_voice(p)]
    measured: dict[int, float] = {}

    def level(i: int) -> float:
        if i not in measured:
            measured[i] = sounds.loudness(parts[i], sr)
        return measured[i]

    levels = []
    for i, part in enumerate(parts):
        if isinstance(part, Sound):
            before = [v for v in voices if v < i]
            after = [v for v in voices if v > i]
            near = before[-1] if before else after[0] if after else None
            levels.append(float(np.clip(level(near), *SPEECH_RANGE)) if near is not None else sounds.DEFAULT_LOUDNESS)
    return levels


def assemble(groups, speed: float, sr: int, stretch, rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """groups : [(morceaux, variations)], un morceau étant de la voix, un silence ou un Sound.
    Retourne les sons à mettre bout à bout."""
    rng = rng or np.random.default_rng()
    flat = [(i, part) for i, (parts, _) in enumerate(groups) for part in parts]
    parts = [p for _, p in flat]
    count = sum(isinstance(p, Sound) for p in parts)
    extra = max(0, sounds.MAX_SOUNDS_PER_MESSAGE - count) if count == 1 else 0  # déjà une rafale sinon
    levels = iter(_levels(parts, sr) if count else ())  # sans bruitage : aucune mesure de volume
    solid = [k for k, p in enumerate(parts) if isinstance(p, Sound) or is_voice(p)]
    out: list[list[np.ndarray]] = [[] for _ in groups]

    def gap(bounds) -> np.ndarray:
        return np.zeros(int(sr * rng.uniform(*bounds)), dtype=np.float32)

    for k, (i, part) in enumerate(flat):
        _, keys = groups[i]
        before = max((s for s in solid if s < k), default=None)
        after = min((s for s in solid if s > k), default=None)
        sound_before = before is not None and isinstance(parts[before], Sound)
        sound_after = after is not None and isinstance(parts[after], Sound)
        if isinstance(part, Sound):
            audio = sounds.make_sound(part.name, sr, rng, target=next(levels), extra=extra)
            out[i].append(stretch(audio, styles_mod.effective_speed(1.0, keys)))
            if after is not None:
                out[i].append(gap(BETWEEN_SOUNDS if sound_after else AFTER_SOUND))
        elif k in solid:
            audio = part
            if sound_before or sound_after:  # l'attente est réglée ici, pas par le moteur de voix
                audio = sounds.trim(audio, sr, VOICE_TRIM_DB, start=sound_before, end=sound_after)
                audio = sounds.fade(audio, sr, 0.003 if sound_before else 0, 0.005 if sound_after else 0)
            out[i].append(stretch(audio, styles_mod.effective_speed(speed, keys)))
            if sound_after:
                out[i].append(gap(BEFORE_SOUND))
        elif not (sound_before or sound_after):  # pause entre deux phrases
            out[i].append(part[: int(part.size / styles_mod.effective_speed(speed, keys))])
    result = []
    for pieces, (_, keys) in zip(out, groups):
        if not pieces:
            continue
        audio = np.concatenate(pieces)
        result.append(styles_mod.apply_effects(audio, sr, keys) if keys else audio)
    return result
