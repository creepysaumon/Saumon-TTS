"""Moteur « Classique » : XTTS-v2 (Coqui), le moteur des versions 0.1 à 0.2.

Gardé au choix, voix par voix : sur certaines voix (voix de dessin animé, timbre très
typé), il reste plus fidèle que le moteur expressif. Ses émotions sont aussi jouées par
le modèle : le « latent de ton » (GPT) vient d'un extrait où l'émotion est jouée (celui de
la voix, sinon celui d'un acteur livré avec l'appli), le timbre reste celui de la voix.
Aucun traitement du son.

Licence du modèle : Coqui Public Model License (usage non commercial).
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import numpy as np

from . import light
from .i18n import tr
from .paths import MODELS_DIR

log = logging.getLogger(__name__)

SR = 24000
COND_SECONDS = 60  # durée d'extraits lue pour le ton (au total) et pour le timbre (par extrait)
CODES_PER_SECOND = 22050 / 1024  # pas de génération du modèle
LICENSE_URL = "https://coqui.ai/cpml"
MODEL_DIR = MODELS_DIR / "xtts_v2"
MODEL_REPOS = ("coqui/XTTS-v2", "tts-hub/XTTS-v2")
REQUIRED_FILES = ("config.json", "model.pth", "vocab.json")

LANGUAGES = ("fr", "en", "es", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn",
             "hu", "ko", "ja", "hi")


def xtts_language(code: str | None) -> str:
    """Code de langue XTTS ; une langue qu'il ne parle pas passe en anglais."""
    code = (code or "fr").lower()
    code = {"zh": "zh-cn"}.get(code, code)
    return code if code in LANGUAGES else "en"


def ensure_model_downloaded() -> Path:
    """Télécharge XTTS-v2 (~1,8 Go) dans data/models/xtts_v2 s'il n'y est pas déjà."""
    if all((MODEL_DIR / f).exists() for f in REQUIRED_FILES):
        return MODEL_DIR
    from huggingface_hub import snapshot_download

    errors = []
    for repo in MODEL_REPOS:
        try:
            log.info("Téléchargement du modèle classique depuis huggingface.co/%s (~1,8 Go)...", repo)
            snapshot_download(repo, local_dir=str(MODEL_DIR), token=False,
                              ignore_patterns=["samples/*", "dvae.pth", "*.md", ".gitattributes"])
            if all((MODEL_DIR / f).exists() for f in REQUIRED_FILES):
                return MODEL_DIR
            errors.append(f"{repo} : fichiers manquants")
        except Exception as exc:
            log.warning("Échec du téléchargement depuis %s : %s", repo, exc)
            errors.append(f"{repo} : {exc}")
    raise RuntimeError(tr("Téléchargement du modèle impossible.") + "\n" + "\n".join(errors))


def longest(text: str) -> float:
    """Durée maximale (s) d'une phrase. Un chiffre ou un caractère chinois, japonais ou coréen
    se dit bien plus lentement qu'une lettre."""
    spoken = re.sub(r"\d", "0000", text)
    return light.longest(re.sub(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", "000", spoken))


class ClassicModel:
    """XTTS-v2 chargé directement (sans le gestionnaire de Coqui)."""

    def __init__(self, model_dir: Path, device: str):
        os.environ["COQUI_TOS_AGREED"] = "1"  # licence acceptée dans l'interface
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models import xtts as xtts_module

        from .audio_io import load_mono

        # torchaudio.load exige ffmpeg/torchcodec sous Windows : soundfile + librosa à la place.
        def _load_audio(path, sampling_rate):
            return torch.from_numpy(load_mono(path, sampling_rate)).unsqueeze(0)

        xtts_module.load_audio = _load_audio
        config = XttsConfig()
        config.load_json(str(Path(model_dir) / "config.json"))
        self.xtts = xtts_module.Xtts(config)
        self.xtts.load_checkpoint(config, checkpoint_dir=str(model_dir), eval=True)
        self.device = "cpu"
        self.to(device)

    def to(self, device: str) -> "ClassicModel":
        self.xtts = self.xtts.to(device)
        self.device = device
        return self

    def latents(self, paths: list[str]):
        """(latent de ton, empreinte de timbre) calculés sur les extraits : 60 s s'ils les ont."""
        return self.xtts.get_conditioning_latents(
            audio_path=list(paths), gpt_cond_len=COND_SECONDS, max_ref_length=COND_SECONDS, sound_norm_refs=False
        )

    def speak(self, text: str, language: str | None, gpt, spk, temperature: float = 0.7) -> np.ndarray:
        """Une phrase -> signal float32 à 24 kHz. Sans limite, une phrase de trois mots qui ne
        s'arrête pas durerait 25 s."""
        head = self.xtts.gpt
        usual = head.max_gen_mel_tokens  # limite du modèle, quel que soit le texte
        codes = min(usual, int(longest(text) * CODES_PER_SECOND))

        def ask() -> np.ndarray:
            wav = self.xtts.inference(text, xtts_language(language), gpt, spk, temperature=temperature,
                                      speed=1.0, enable_text_splitting=False)["wav"]
            if hasattr(wav, "cpu"):
                wav = wav.cpu().numpy()
            return np.asarray(wav, dtype=np.float32)

        head.max_gen_mel_tokens = codes
        try:
            return light.good_take(ask, codes / CODES_PER_SECOND)
        finally:
            head.max_gen_mel_tokens = usual
