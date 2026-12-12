"""Séparateur voix / musique : Hybrid Demucs (Meta), fourni avec torchaudio.

Choisi après comparaison avec Mel-Band RoFormer et TIGER-DnR sur de la parole mélangée à de la
musique et à du souffle : la voix la plus proche de l'originale dans presque tous les cas, de
loin celui qui abîme le moins une voix déjà propre, et aucune dépendance de plus.
"""

from __future__ import annotations

import hashlib
import logging
import ssl
import urllib.request
import warnings
from pathlib import Path

import numpy as np

from .i18n import tr
from .paths import MODELS_DIR

log = logging.getLogger(__name__)

MODEL_URL = "https://download.pytorch.org/torchaudio/models/hdemucs_high_trained.pt"
MODEL_SHA256 = "a004b2790d73ffeaa535db458a1a79b539dfdbafbccc31f275d07e632ebd7816"
MODEL_PATH = MODELS_DIR / "hdemucs" / "hdemucs_high_trained.pt"
SOURCES = ["drums", "bass", "other", "vocals"]
SR = 44100
CHUNK = SR * 8  # traité par morceaux de 8 s qui se chevauchent de moitié


def ensure_model_downloaded() -> Path:
    """Télécharge le séparateur (~320 Mo) dans data/models/hdemucs s'il n'y est pas déjà."""
    if MODEL_PATH.exists():
        return MODEL_PATH
    log.info("Téléchargement du séparateur voix / musique (~320 Mo)...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    part = MODEL_PATH.with_suffix(".part")
    digest = hashlib.sha256()
    try:
        try:
            import certifi

            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            context = ssl.create_default_context()
        with urllib.request.urlopen(MODEL_URL, timeout=60, context=context) as src, open(part, "wb") as dst:
            while block := src.read(1 << 20):
                digest.update(block)
                dst.write(block)
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError("fichier incomplet ou modifié")
        part.replace(MODEL_PATH)
    except Exception as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(tr("Téléchargement du modèle impossible.") + f"\n{exc}") from exc
    return MODEL_PATH


class Separator:
    def __init__(self, device: str):
        import torch

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # avertissements de torchaudio sans effet ici
            from torchaudio.models import hdemucs_high

            model = hdemucs_high(sources=SOURCES)
        model.load_state_dict(torch.load(ensure_model_downloaded(), map_location="cpu", weights_only=True))
        self.device = device
        self.model = model.to(device).eval()

    def voice(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """La voix seule, de même durée et de même niveau que dans `audio` (mono)."""
        import librosa
        import torch

        x = torch.from_numpy(librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SR))
        mean, std = x.mean(), x.std() + 1e-8
        hop = CHUNK // 2
        padded = torch.nn.functional.pad((x - mean) / std, (hop, hop + CHUNK))
        out, weight = torch.zeros_like(padded), torch.zeros_like(padded)
        window = torch.hann_window(CHUNK) + 1e-4  # fondu entre les morceaux
        with torch.inference_mode():
            for start in range(0, x.numel() + hop, hop):
                chunk = padded[start: start + CHUNK].to(self.device)
                stems = self.model(chunk[None, None].repeat(1, 2, 1))
                voice = stems[0, SOURCES.index("vocals")].mean(0).cpu()
                out[start: start + CHUNK] += voice * window
                weight[start: start + CHUNK] += window
        voice = (out / weight.clamp(min=1e-4))[hop: hop + x.numel()] * std
        return librosa.resample(voice.numpy(), orig_sr=SR, target_sr=sr)[: audio.size]
