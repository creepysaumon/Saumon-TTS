"""Nettoyage des extraits : garde la voix, retire la musique et le bruit de fond.

Le séparateur (separator.py) coupe l'extrait en deux : la voix, et tout le reste. On regarde
ce que pèse ce reste :
  * presque rien : l'extrait était déjà propre, on n'y touche pas (une séparation inutile ne
    peut qu'abîmer le timbre) ;
  * sinon, on garde la voix seule ;
  * si la « voix » trouvée est minuscule, le séparateur s'est trompé (voix de dessin animé
    prise pour un bruitage...) : on garde l'extrait d'origine.

Pas de débruiteur en plus : le souffle part déjà avec le reste.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SR = 24000             # extraits des voix
CLEAN_DB = -25.0       # reste plus faible que ça par rapport à la voix : extrait déjà propre
MIN_VOICE_DB = -12.0   # voix trouvée plus faible que ça par rapport à l'extrait : erreur
VRAM_NEEDED = 3.0      # mémoire graphique libre (Go) pour nettoyer sur le GPU


@dataclass(frozen=True)
class CleanResult:
    changed: bool      # False : extrait gardé tel quel
    residue_db: float  # niveau de ce qui entoure la voix, par rapport à elle
    seconds: float     # durée de l'extrait obtenu


def _energy(x: np.ndarray) -> float:
    return float(np.mean(x.astype(np.float64) ** 2)) if x.size else 0.0


def _db(a: float, b: float) -> float:
    return 10 * float(np.log10((a + 1e-12) / (b + 1e-12)))


def keep_voice(audio: np.ndarray, voice: np.ndarray) -> tuple[np.ndarray | None, float]:
    """(voix à garder ou None si l'extrait doit rester tel quel, niveau du reste en dB)."""
    voice = voice[: audio.size]
    if voice.size < audio.size:
        voice = np.pad(voice, (0, audio.size - voice.size))
    e_voice = _energy(voice)
    residue = _db(_energy(audio - voice), e_voice)
    if not np.isfinite(voice).all() or e_voice < 1e-7 or _db(e_voice, _energy(audio)) < MIN_VOICE_DB:
        return None, residue
    if residue < CLEAN_DB:
        return None, residue
    return voice, residue


class Cleaner:
    """Nettoie des fichiers. Le séparateur est chargé au premier extrait ; release() le libère."""

    def __init__(self, device: str = "auto"):
        self.requested_device = device
        self._separator = None
        self._lock = threading.Lock()

    def _pick_device(self) -> str:
        import torch

        from . import accel

        accel.prepare_environment()
        device = accel.pick_device(torch, self.requested_device)
        if device == "cuda" and (accel.free_memory(torch, device) or 0.0) < VRAM_NEEDED:
            log.info("Mémoire graphique occupée : nettoyage des extraits sur le processeur.")
            return "cpu"
        return device

    def _separate(self, audio: np.ndarray) -> np.ndarray:
        from .separator import Separator

        if self._separator is None:
            self._separator = Separator(self._pick_device())
        try:
            return self._separator.voice(audio, SR)
        except Exception as exc:
            if self._separator.device == "cpu":
                raise
            log.warning("Nettoyage impossible sur le GPU (%s) : passage sur le processeur.", exc)
            self.release()
            self._separator = Separator("cpu")
            return self._separator.voice(audio, SR)

    def __call__(self, src: str | Path, dst: str | Path) -> CleanResult:
        """Nettoie src. dst n'est écrit que si le résultat change quelque chose."""
        import librosa
        import soundfile as sf

        from .audio_io import load_mono

        audio = load_mono(str(src), SR)
        seconds = audio.size / SR
        if audio.size < SR // 10:
            return CleanResult(False, -120.0, seconds)
        t0 = time.time()
        with self._lock:
            voice, residue = keep_voice(audio, self._separate(audio))
        log.info("Nettoyage de %s : reste à %.0f dB, %s (%.1f s)", Path(src).name, residue,
                 "extrait gardé tel quel" if voice is None else "musique et bruit retirés", time.time() - t0)
        if voice is None:
            return CleanResult(False, residue, seconds)
        voice, _ = librosa.effects.trim(voice, top_db=35)  # l'intro musicale est devenue du silence
        peak = float(np.abs(voice).max())
        sf.write(str(dst), voice / peak * 0.9, SR, subtype="PCM_16", format="WAV")
        return CleanResult(True, residue, voice.size / SR)

    def release(self) -> None:
        """Rend la mémoire (graphique) du séparateur."""
        if self._separator is None:
            return
        on_gpu = self._separator.device == "cuda"
        self._separator = None
        gc.collect()
        if on_gpu:
            import torch

            torch.cuda.empty_cache()
