"""Moteur « Classique » : XTTS-v2 (Coqui), le moteur des versions 0.1 à 0.2.

Gardé au choix, voix par voix : sur certaines voix (voix de dessin animé, timbre très
typé), il reste plus fidèle que le moteur expressif. Ses émotions sont aussi jouées par
le modèle : le « latent de ton » (GPT) vient d'un extrait où l'émotion est jouée (celui de
la voix, sinon celui d'un acteur livré avec l'appli), le timbre reste celui de la voix.
Aucun traitement du son.

Licence du modèle : Coqui Public Model License (usage non commercial).
"""

from __future__ import annotations

import gc
import logging
import os
import re
from pathlib import Path

import numpy as np

from . import accel, download, light
from .download import File
from .paths import MODELS_DIR

log = logging.getLogger(__name__)

SR = 24000
COND_SECONDS = 60  # durée d'extraits lue pour le ton (au total) et pour le timbre (par extrait)
CODES_PER_SECOND = 22050 / 1024  # pas de génération du modèle
BITS = 8  # poids du modèle sur une carte graphique
PIECE, MARGIN = 128, 32  # son fabriqué par morceaux de 1,4 s, et ce qu'il lui faut de chaque côté
LICENSE_URL = "https://coqui.ai/cpml"
MODEL_DIR = MODELS_DIR / "xtts_v2"
_SHARED = (
    File("vocab.json", 361219, "928260878a59da8a72a2a5b7687fea29d5106137669d90945430fe17e415304a"),
    File("mel_stats.pth", 1067, "1f69422a8a8f344c4fca2f0c6b8d41d2151d6615b7321e48e6bb15ae949b119c"),
    File("speakers_xtts.pth", 7754818, "f0f6137c19a4eab0cbbe4c99b5babacf68b1746e50da90807708c10e645b943b"),
)
# Dépôt, version figée, fichiers. Le second est une copie, au cas où le premier disparaîtrait.
MODEL_REPOS = (
    ("coqui/XTTS-v2", "6c2b0d75eae4b7047358e3b6bd9325f857d43f77", (
        File("LICENSE.txt", 4014, "190f6d7c19b8984f91b97712b94ce92d2b2e640fc677dacab966e955ece9d043"),
        File("config.json", 4368, "ef262b1454dd2a77e1461b0b2cd53e19b8a7624cc131b837d36df67356bc75e8"), *_SHARED,
        File("model.pth", 1867929118, "c7ea20001c6a0a841c77e252d8409f6a74fb423e79b3206a0771ba5989776187"))),
    ("tts-hub/XTTS-v2", "345b56f6fbe25cca7103f7f34e471b8fe8e4945f", (
        File("LICENSE.txt", 4031, "fda132099f7fbc6045f64d986e531528436bb62b6325213f45ce2a1f9e9cd58c"),
        File("config.json", 4031, "d302a22c94a06726f978c1118a9250856c027f061f19b8c0d902794ca49ea2a5"), *_SHARED,
        File("model.pth", 1867929383, "d5822cb1d4bf97c418855e326562a934caa20cef01ebf4c90bf792df0fd5b99e"))),
)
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
    first = None
    for repo, revision, files in MODEL_REPOS:
        try:
            download.fetch_all(download.huggingface_url(repo, revision), files, MODEL_DIR)
            return MODEL_DIR
        except download.DownloadError as exc:
            log.warning("Échec du téléchargement depuis %s : %s", repo, exc)
            first = first or exc
    raise first


def longest(text: str) -> float:
    """Durée maximale (s) d'une phrase. Un chiffre ou un caractère chinois, japonais ou coréen
    se dit bien plus lentement qu'une lettre."""
    spoken = re.sub(r"\d", "0000", text)
    return light.longest(re.sub(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", "000", spoken))


def _short_memory(steps: int = 128):
    """Mémoire de travail d'une phrase : en demi-précision, et agrandie par paliers. Celle de
    transformers est recopiée à chaque pas, ce qui éparpille la mémoire de la carte."""
    import torch
    from transformers.cache_utils import Cache, DynamicLayer

    class Layer(DynamicLayer):
        length = 0

        def get_seq_length(self) -> int:
            return self.length

        def reset(self) -> None:
            self.keys = self.values = None
            self.length = 0

        def _room(self, old, like, size: int):
            new = torch.empty(*like.shape[:2], size, like.shape[3], dtype=torch.float16, device=like.device)
            if self.length:
                new[:, :, :self.length] = old[:, :, :self.length]
            return new

        def update(self, key_states, value_states, *args, **kwargs):
            end = self.length + key_states.shape[2]
            if self.keys is None or end > self.keys.shape[2]:
                size = (end + steps) // steps * steps
                self.keys = self._room(self.keys, key_states, size)
                self.values = self._room(self.values, value_states, size)
                self.is_initialized = True
            self.keys[:, :, self.length:end] = key_states
            self.values[:, :, self.length:end] = value_states
            self.length = end
            return self.keys[:, :, :end].to(key_states.dtype), self.values[:, :, :end].to(value_states.dtype)

    return Cache(layer_class_to_replicate=Layer)


def _in_pieces(decode):
    """Fabrique le son par morceaux : la mémoire demandée ne dépend plus de la longueur de la phrase.
    Chaque morceau est calculé avec ses voisins, puis rogné : le son est le même que d'un seul tenant."""
    import torch

    def decode_pieces(z, g=None):
        total, out = z.shape[-1], []
        for start in range(0, total, PIECE):
            end = min(total, start + PIECE)
            left, right = max(0, start - MARGIN), min(total, end + MARGIN)
            wav = decode(z[..., left:right], g=g)
            rate = wav.shape[-1] // (right - left)
            out.append(wav[..., (start - left) * rate: (end - left) * rate].cpu())
        return torch.cat(out, dim=-1)

    return decode_pieces


class ClassicModel:
    """XTTS-v2 chargé directement (sans le gestionnaire de Coqui)."""

    device = "cpu"
    _memory = None  # mémoire de travail de la phrase en cours, sur une carte graphique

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

        class Xtts(xtts_module.Xtts):
            # Le modèle est réparti entre la carte et le processeur : on lui dit où calculer.
            device = "cpu"

        self._new = Xtts
        self._config = XttsConfig()
        self._config.load_json(str(Path(model_dir) / "config.json"))
        self.model_dir = Path(model_dir)
        self._load(device)

    def _load(self, device: str) -> None:
        self.xtts = self._new(self._config)
        self.xtts.load_checkpoint(self._config, checkpoint_dir=str(self.model_dir), eval=True)
        self.device = device
        if device in ("cpu", "mps"):  # Mac : la mémoire est partagée avec le processeur
            self.xtts.to(device)
            self.xtts.device = device
        else:
            self._to_card(device)

    def _to_card(self, device: str) -> None:
        """Sur la carte : ce qui sert à chaque phrase, compressé. L'analyse d'une voix, faite une
        seule fois, reste sur le processeur."""
        import torch

        from . import compact

        xtts, gpt = self.xtts, self.xtts.gpt
        compact.compress(gpt.gpt, BITS, torch.float32)
        for module in (gpt.gpt, gpt.text_embedding, gpt.mel_embedding, gpt.text_pos_embedding,
                       gpt.mel_pos_embedding, gpt.final_norm, gpt.mel_head, gpt.gpt_inference,
                       xtts.hifigan_decoder.waveform_decoder):
            module.to(device)
        gpt.gpt.config.use_cache = False  # la relecture finale de la phrase n'a pas besoin de mémoire
        replay = gpt.forward

        def replay_alone(*args, **kwargs):
            self._memory.reset()
            accel.release_memory(torch, device)
            return replay(*args, **kwargs)

        gpt.forward = replay_alone
        decoder = xtts.hifigan_decoder.waveform_decoder
        decoder.forward = _in_pieces(decoder.forward)
        xtts.device = device

    def to(self, device: str) -> "ClassicModel":
        """Les poids compressés ne servent que sur une carte : on relit le modèle."""
        if device != self.device:
            self.xtts = self._memory = None
            gc.collect()  # rend la mémoire de la carte avant de relire
            self._load(device)
        return self

    def latents(self, paths: list[str]):
        """(latent de ton, empreinte de timbre) calculés sur les extraits : 60 s s'ils les ont."""
        def analyze():
            return self.xtts.get_conditioning_latents(
                audio_path=list(paths), gpt_cond_len=COND_SECONDS, max_ref_length=COND_SECONDS, sound_norm_refs=False
            )

        if self.device in ("cpu", "mps"):
            return analyze()
        self.xtts.device = "cpu"  # voir _to_card
        try:
            return tuple(latent.to(self.device) for latent in analyze())
        finally:
            self.xtts.device = self.device

    def speak(self, text: str, language: str | None, gpt, spk, temperature: float = 0.7) -> np.ndarray:
        """Une phrase -> signal float32 à 24 kHz. Sans limite, une phrase de trois mots qui ne
        s'arrête pas durerait 25 s."""
        import torch

        head = self.xtts.gpt
        usual = head.max_gen_mel_tokens  # limite du modèle, quel que soit le texte
        codes = min(usual, int(longest(text) * CODES_PER_SECOND))

        def ask() -> np.ndarray:
            extra = {}
            if self.device not in ("cpu", "mps"):
                accel.release_memory(torch, self.device)  # ne pas empiler les réserves des phrases passées
                self._memory = extra["past_key_values"] = _short_memory()
            wav = self.xtts.inference(text, xtts_language(language), gpt, spk, temperature=temperature,
                                      speed=1.0, enable_text_splitting=False, **extra)["wav"]
            if hasattr(wav, "cpu"):
                wav = wav.cpu().numpy()
            return np.asarray(wav, dtype=np.float32)

        head.max_gen_mel_tokens = codes
        try:
            return light.good_take(ask, codes / CODES_PER_SECOND)
        finally:
            head.max_gen_mel_tokens = usual
