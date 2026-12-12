"""Moteur TTS : XTTS-v2 (Coqui, idiap/coqui-ai-TTS), clonage de voix zero-shot, en local."""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path

import numpy as np

from . import accel, sounds, styles as styles_mod
from .i18n import tr
from .paths import MODELS_DIR
from .voices import Voice

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
LICENSE_URL = "https://coqui.ai/cpml"

_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


def split_text(text: str, limit: int = 220) -> list[str]:
    """Découpe le texte en morceaux sous la limite de caractères de XTTS."""
    chunks: list[str] = []
    current = ""
    for sentence in _SENTENCE_RE.split(text.strip()):
        if len(sentence) > limit and current:
            chunks.append(current)
            current = ""
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > limit:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return [c for c in chunks if c]


MODEL_DIR = MODELS_DIR / "xtts_v2"
MODEL_REPOS = ("coqui/XTTS-v2", "tts-hub/XTTS-v2")
_REQUIRED_FILES = ("config.json", "model.pth", "vocab.json")


def ensure_model_downloaded() -> Path:
    """Télécharge XTTS-v2 (~1,8 Go) dans data/models/xtts_v2 s'il n'y est pas déjà."""
    if all((MODEL_DIR / f).exists() for f in _REQUIRED_FILES):
        return MODEL_DIR
    from huggingface_hub import snapshot_download

    errors = []
    for repo in MODEL_REPOS:
        try:
            log.info("Téléchargement du modèle depuis huggingface.co/%s (~1,8 Go)...", repo)
            snapshot_download(
                repo,
                local_dir=str(MODEL_DIR),
                token=False,
                ignore_patterns=["samples/*", "dvae.pth", "*.md", ".gitattributes"],
            )
            if all((MODEL_DIR / f).exists() for f in _REQUIRED_FILES):
                log.info("Modèle téléchargé dans %s", MODEL_DIR)
                return MODEL_DIR
            errors.append(f"{repo} : fichiers manquants")
        except Exception as exc:
            log.warning("Échec du téléchargement depuis %s : %s", repo, exc)
            errors.append(f"{repo} : {exc}")
    raise RuntimeError(tr("Téléchargement du modèle impossible.") + "\n" + "\n".join(errors))


class TTSEngine:
    def __init__(self, device: str = "auto"):
        self.requested_device = device
        self.device = "cpu"
        self.device_label = accel.describe(None, "cpu")
        self._model = None
        self._lock = threading.RLock()
        self._latents: dict[str, tuple] = {}
        # Appelé (avec le nouveau libellé) si le GPU échoue et qu'on passe au processeur.
        self.on_device_change = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> str:
        """Charge le modèle (télécharge ~1,8 Go la première fois). Retourne le périphérique."""
        with self._lock:
            if self._model is not None:
                return self.device
            # Un éventuel jeton Hugging Face invalide sur le PC ferait échouer le
            # téléchargement (erreur 401) : le modèle est public, on n'en envoie aucun.
            os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
            os.environ["COQUI_TOS_AGREED"] = "1"  # licence acceptée dans l'interface
            accel.prepare_environment()

            import torch
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models import xtts as xtts_module

            from .audio_io import load_mono

            # Remplace le chargeur audio de XTTS (torchaudio.load exige ffmpeg/torchcodec
            # sous Windows) par soundfile + librosa.
            def _load_audio(path, sampling_rate):
                return torch.from_numpy(load_mono(path, sampling_rate)).unsqueeze(0)

            xtts_module.load_audio = _load_audio

            self.device = accel.pick_device(torch, self.requested_device)
            model_dir = ensure_model_downloaded()
            config = XttsConfig()
            config.load_json(str(model_dir / "config.json"))
            model = xtts_module.Xtts(config)
            model.load_checkpoint(config, checkpoint_dir=str(model_dir), eval=True)
            self.device_label = accel.describe(torch, self.device)
            log.info("Chargement de XTTS-v2 sur %s...", self.device_label)
            try:
                self._model = model.to(self.device)
            except Exception as exc:
                if self.device == "cpu":
                    raise
                log.warning("Le GPU refuse le modèle (%s) : passage sur le processeur.", exc)
                self.device, self.device_label = "cpu", accel.describe(torch, "cpu")
                self._model = model.to("cpu")
            log.info("Modèle chargé.")
            return self.device

    def _get_latents(self, voice: Voice):
        import torch

        key = str(voice.folder)
        if key in self._latents:
            return self._latents[key]
        path = voice.latents_path
        if path.exists():
            try:
                data = torch.load(path, map_location=self.device)
                if data.get("samples") == voice.samples:
                    lat = (data["gpt"].to(self.device), data["spk"].to(self.device))
                    self._latents[key] = lat
                    return lat
            except Exception as exc:  # cache corrompu : on recalcule
                log.warning("Cache de voix ignoré (%s)", exc)
        log.info("Analyse de la voix « %s »...", voice.name)
        gpt, spk = self._model.get_conditioning_latents(
            audio_path=voice.sample_paths, gpt_cond_len=30, max_ref_length=60, sound_norm_refs=False
        )
        torch.save({"samples": voice.samples, "gpt": gpt.cpu(), "spk": spk.cpu()}, path)
        self._latents[key] = (gpt, spk)
        return gpt, spk

    def _get_style_latent(self, voice: Voice, style: str):
        """Latent de ton calculé sur l'extrait d'émotion de la voix (ou None s'il n'y en a pas).

        Le timbre (speaker embedding) reste celui de la voix normale : seul le ton change.
        """
        import torch

        samples = voice.style_samples(style)
        if not samples:
            return None
        names = [Path(s).name for s in samples]
        key = f"{voice.folder}#{style}"
        cached = self._latents.get(key)
        if cached is not None and cached[1] == names:
            return cached[0]
        path = voice.style_dir(style) / "latents.pt"
        gpt = None
        if path.exists():
            try:
                data = torch.load(path, map_location=self.device)
                if data.get("samples") == names:
                    gpt = data["gpt"].to(self.device)
            except Exception as exc:
                log.warning("Cache d'émotion ignoré (%s)", exc)
        if gpt is None:
            log.info("Analyse de l'extrait « %s » de la voix « %s »...", style, voice.name)
            gpt, _ = self._model.get_conditioning_latents(
                audio_path=samples, gpt_cond_len=30, max_ref_length=60, sound_norm_refs=False
            )
            torch.save({"samples": names, "gpt": gpt.cpu()}, path)
        self._latents[key] = (gpt, names)
        return gpt

    def _fall_back_to_cpu(self, exc: Exception) -> None:
        """Certaines opérations de XTTS manquent sur ROCm, XPU ou Metal : on finit sur le CPU."""
        log.warning(
            "Échec sur %s (%s: %s) : passage sur le processeur.", self.device_label, type(exc).__name__, exc
        )
        self._model = self._model.to("cpu")
        self._latents = {
            k: tuple(t.cpu() if hasattr(t, "cpu") else t for t in lat) for k, lat in self._latents.items()
        }
        self.device, self.device_label = "cpu", accel.describe(None, "cpu")
        if self.on_device_change:
            self.on_device_change(self.device_label)

    def _with_cpu_fallback(self, fn):
        try:
            return fn()
        except Exception as exc:
            if self.device == "cpu":
                raise
            self._fall_back_to_cpu(exc)
            return fn()

    def prepare_voice(self, voice: Voice) -> None:
        with self._lock:
            self.load()
            self._with_cpu_fallback(lambda: self._get_latents(voice))

    def forget_voice(self, voice: Voice) -> None:
        prefix = str(voice.folder)
        for key in [k for k in self._latents if k == prefix or k.startswith(prefix + "#")]:
            self._latents.pop(key, None)

    def synthesize(
        self, text: str, voice: Voice, speed: float = 1.0, temperature: float = 0.7,
        styles: list[str] | None = None, get_voice=None,
    ) -> np.ndarray:
        """Retourne un signal float32 mono à 24 kHz.

        text peut contenir des balises : « (fear) j'ai peur (fart) (vox:bob) (lang:en) hello ».
        styles : variations appliquées dès le début du texte. get_voice(nom) -> Voice | None
        sert aux balises (vox:...) ; une voix introuvable laisse la voix du message.
        """
        segs = styles_mod.segments(text, styles or [])
        with self._lock:
            self.load()
            pieces = self._with_cpu_fallback(
                lambda: self._synthesize(segs, voice, speed, temperature, get_voice)
            )
        # Le traitement du son se fait hors du verrou : la synthèse suivante peut commencer.
        out = []
        for audio, keys, with_sample in pieces:
            if keys:
                audio = styles_mod.apply_effects(audio, SAMPLE_RATE, keys, with_sample)
            out.append(audio)
        if not out:
            return np.zeros(int(SAMPLE_RATE * 0.15), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)

    def _emotion_latent(self, voice: Voice, keys, gpt):
        """Latent de ton : celui de l'extrait de la première émotion qui en a un."""
        for style in styles_mod.get_styles(keys):
            if style.emotion:
                style_gpt = self._get_style_latent(voice, style.key)
                if style_gpt is not None:
                    return style_gpt, {style.key}
        return gpt, set()

    def _synthesize(
        self, segs, voice: Voice, speed: float, temperature: float, get_voice=None
    ) -> list[tuple[np.ndarray, tuple[str, ...], set[str]]]:
        """Synthèse brute. Les morceaux consécutifs de mêmes variations sont regroupés, pour
        que les effets (écho...) s'appliquent d'un seul tenant."""
        voices: dict[str | None, Voice] = {None: voice}

        def voice_for(name):
            if name not in voices:
                found = get_voice(name) if get_voice else None
                if found is None:
                    log.warning("Voix introuvable : %s (voix du message utilisée)", name)
                voices[name] = found or voice
            return voices[name]

        silence = np.zeros(int(SAMPLE_RATE * 0.15), dtype=np.float32)
        groups: list[tuple[list[np.ndarray], tuple[str, ...], set[str]]] = []
        for seg in segs:
            # Les émotions (pitch, saturation, tremblement...) ne s'appliquent qu'à la voix :
            # un vrai pet passé dedans sonne faux. Les effets (écho, radio...) restent.
            keys_for = seg.styles
            if seg.kind == "sound":
                keys_for = tuple(k for k in seg.styles if not styles_mod.STYLES[k].emotion)
            if not groups or groups[-1][1] != keys_for:
                groups.append(([], keys_for, set()))
            parts, keys, with_sample = groups[-1]
            if seg.kind == "sound":
                parts.extend([sounds.make_sound(seg.value, SAMPLE_RATE), silence])
                continue
            if not re.search(r"\w", seg.value):  # ponctuation seule entre deux balises
                continue
            v = voice_for(seg.voice)
            base_gpt, spk = self._get_latents(v)  # en cache après la première fois
            gpt, found = self._emotion_latent(v, keys, base_gpt)
            with_sample |= found
            sp, temp = styles_mod.generation_params(speed, temperature, keys)
            text = styles_mod.apply_text(seg.value, keys)
            parts.extend(self._speak(text, seg.lang or v.language, gpt, spk, sp, temp))
        return [(np.concatenate(p), k, w) for p, k, w in groups if p]

    def _speak(self, text, language, gpt, spk, speed, temperature) -> list[np.ndarray]:
        parts = []
        silence = np.zeros(int(SAMPLE_RATE * 0.15), dtype=np.float32)
        for chunk in split_text(text):
            out = self._model.inference(
                chunk,
                language,
                gpt,
                spk,
                temperature=temperature,
                speed=speed,
                enable_text_splitting=False,
            )
            wav = out["wav"]
            if hasattr(wav, "cpu"):
                wav = wav.cpu().numpy()
            parts.extend([np.asarray(wav, dtype=np.float32), silence])
        return parts
