"""Moteur TTS : clonage de voix expressif, en local (Chatterbox Multilingual V3, licence MIT).

Les émotions sont jouées par le modèle lui-même (voir expressive.py et styles.py) :
aucun traitement du son n'est appliqué aux émotions. Seuls les effets demandés
explicitement ((robot), (demon), (helium), (radio), (echo)) modifient le son.
"""

from __future__ import annotations

import logging
import os
import random
import re
import shutil
import threading
from pathlib import Path

import numpy as np

from . import accel, sounds, styles as styles_mod
from .expressive import MODEL_FILES, REPO_ID, REQUIRED_FILES, SR, model_language
from .i18n import tr
from .paths import ASSETS_DIR, MODELS_DIR
from .voices import Voice

log = logging.getLogger(__name__)

SAMPLE_RATE = SR
LICENSE_URL = "https://github.com/resemble-ai/chatterbox/blob/master/LICENSE"
CACHE_VERSION = 2  # 1 = XTTS (latents.pt), 2 = Chatterbox (voix.pt)
EMOTIONS_DIR = ASSETS_DIR / "emotions"

_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


def split_text(text: str, limit: int = 250) -> list[str]:
    """Découpe le texte en morceaux de phrases complètes sous `limit` caractères."""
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


MODEL_DIR = MODELS_DIR / "chatterbox"
OLD_MODEL_DIRS = (MODELS_DIR / "xtts_v2",)  # anciens modèles, supprimés une fois le nouveau prêt


def ensure_model_downloaded() -> Path:
    """Télécharge le modèle (~3,2 Go) dans data/models/chatterbox s'il n'y est pas déjà."""
    if all((MODEL_DIR / f).exists() for f in REQUIRED_FILES):
        return MODEL_DIR
    from huggingface_hub import snapshot_download

    try:
        log.info("Téléchargement du modèle depuis huggingface.co/%s (~3,2 Go)...", REPO_ID)
        snapshot_download(REPO_ID, local_dir=str(MODEL_DIR), token=False, allow_patterns=list(MODEL_FILES))
    except Exception as exc:
        log.warning("Échec du téléchargement : %s", exc)
        raise RuntimeError(tr("Téléchargement du modèle impossible.") + f"\n{REPO_ID} : {exc}") from exc
    if not all((MODEL_DIR / f).exists() for f in REQUIRED_FILES):
        raise RuntimeError(tr("Téléchargement du modèle impossible.") + f"\n{REPO_ID} : fichiers manquants")
    log.info("Modèle téléchargé dans %s", MODEL_DIR)
    return MODEL_DIR


def remove_old_models() -> None:
    for d in OLD_MODEL_DIRS:
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
            log.info("Ancien modèle supprimé : %s", d)


def bundled_emotion_file(prompt: str, gender: str, folder: str = "") -> Path | None:
    """Extrait d'acteur fourni avec l'appli pour une émotion (voix d'homme « m » ou de femme « f »).
    folder="neutral" : le même acteur qui parle normalement (nécessaire au guidage)."""
    base = EMOTIONS_DIR / folder if folder else EMOTIONS_DIR
    for g in (gender, "f" if gender == "m" else "m"):
        for ext in ("ogg", "flac", "wav"):
            p = base / f"{prompt}_{g}.{ext}"
            if p.exists():
                return p
    return None


def time_stretch(audio: np.ndarray, speed: float) -> np.ndarray:
    """Vitesse réglée par le streamer (le modèle parle à son rythme naturel)."""
    if abs(speed - 1.0) < 0.02 or audio.size < 2048:
        return audio
    import librosa

    return librosa.effects.time_stretch(audio.astype(np.float32), rate=speed).astype(np.float32)


class TTSEngine:
    def __init__(self, device: str = "auto"):
        self.requested_device = device
        self.device = "cpu"
        self.device_label = accel.describe(None, "cpu")
        self._model = None
        self._lock = threading.RLock()
        self._voices: dict[str, tuple[object, list[str]]] = {}
        self._guides: dict[str, tuple[object, list[str]]] = {}
        self._rng = random.Random()
        # Appelé (avec le nouveau libellé) si le GPU échoue et qu'on passe au processeur.
        self.on_device_change = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> str:
        """Charge le modèle (télécharge ~3,2 Go la première fois). Retourne le périphérique."""
        with self._lock:
            if self._model is not None:
                return self.device
            # Un éventuel jeton Hugging Face invalide sur le PC ferait échouer le
            # téléchargement (erreur 401) : le modèle est public, on n'en envoie aucun.
            os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
            accel.prepare_environment()

            import torch

            from .expressive import ExpressiveModel

            self.device = accel.pick_device(torch, self.requested_device)
            model_dir = ensure_model_downloaded()
            self.device_label = accel.describe(torch, self.device)
            log.info("Chargement du modèle de voix sur %s...", self.device_label)
            try:
                self._model = ExpressiveModel(model_dir, self.device)
            except Exception as exc:
                if self.device == "cpu":
                    raise
                log.warning("Le GPU refuse le modèle (%s) : passage sur le processeur.", exc)
                self.device, self.device_label = "cpu", accel.describe(torch, "cpu")
                self._model = ExpressiveModel(model_dir, "cpu")
            remove_old_models()
            log.info("Modèle chargé.")
            return self.device

    # ------------------------------------------------------------------ voix
    @staticmethod
    def _load_samples(paths: list[str]) -> list[np.ndarray]:
        from .audio_io import load_mono

        return [load_mono(p, SR) for p in paths]

    @staticmethod
    def _remove_legacy_cache(voice: Voice) -> None:
        """Les caches de l'ancien moteur (XTTS) ne servent plus : on les efface."""
        for p in [voice.folder / "latents.pt", *voice.folder.glob("styles/*/latents.pt")]:
            try:
                p.unlink()
            except OSError:
                pass

    def _get_cond(self, voice: Voice):
        import torch

        from .expressive import VoiceCond

        key = str(voice.folder)
        cached = self._voices.get(key)
        if cached is not None and cached[1] == voice.samples:
            return cached[0]
        self._remove_legacy_cache(voice)
        path = voice.cond_path
        if path.exists():
            try:
                data = torch.load(path, map_location="cpu", weights_only=False)
                if data.get("version") == CACHE_VERSION and data.get("samples") == voice.samples:
                    cond = VoiceCond.from_state(data["state"]).to(self.device)
                    self._voices[key] = (cond, list(voice.samples))
                    return cond
            except Exception as exc:  # cache corrompu : on recalcule
                log.warning("Cache de voix ignoré (%s)", exc)
        log.info("Analyse de la voix « %s » (timbre et intonations)...", voice.name)
        cond = self._model.analyze_voice(self._load_samples(voice.sample_paths))
        torch.save({"version": CACHE_VERSION, "samples": list(voice.samples), "state": cond.state()}, path)
        self._voices[key] = (cond, list(voice.samples))
        return cond

    def _actor_guide(self, key: str, emotion_files: list[str], neutral_files: list[str] | None, cond):
        """Guide d'émotion (ému + neutre de la même personne), en mémoire tant que les fichiers
        ne changent pas. Sans neutre (extrait propre à la voix), le neutre est la voix elle-même."""
        names = [str(f) for f in emotion_files] + ["|"] + [str(f) for f in neutral_files or []]
        cached = self._guides.get(key)
        if cached is not None and cached[1] == names:
            return cached[0]
        emo = np.concatenate(self._load_samples([str(f) for f in emotion_files]))
        if neutral_files:
            neutral = np.concatenate(self._load_samples([str(f) for f in neutral_files]))
            guide = self._model.actor_cond(emo, neutral)
        else:
            guide = (self._model.prompt_tokens(emo), cond.speaker,
                     cond.prompts[0] if cond.prompts else None, cond.speaker)
        self._guides[key] = (guide, names)
        return guide

    def _emotion_guide(self, voice: Voice, cond, keys) -> tuple[object, str]:
        """Extrait-guide de la première émotion demandée : celui que le streamer a fourni
        pour cette voix, sinon celui d'un acteur (même genre de voix) fourni avec l'appli.
        Retourne (jetons ou None, origine : « voice », « asset » ou « »)."""
        for style in styles_mod.get_styles(keys):
            if not style.emotion:
                continue
            own = voice.style_samples(style.key)
            if own:
                return self._actor_guide(f"{voice.folder}#{style.key}", own, None, cond), "voice"
            gender = "m" if 0 < float(getattr(cond, "pitch", 0.0)) < 165 else "f"
            asset = bundled_emotion_file(style.prompt or style.key, gender)
            neutral = bundled_emotion_file(style.prompt or style.key, asset.stem[-1], "neutral") if asset else None
            if asset is not None and neutral is not None:
                return self._actor_guide(f"asset#{asset.name}", [asset], [neutral], cond), "asset"
            return None, ""
        return None, ""

    def _fall_back_to_cpu(self, exc: Exception) -> None:
        """Certaines opérations manquent sur ROCm, XPU ou Metal : on finit sur le CPU."""
        log.warning(
            "Échec sur %s (%s: %s) : passage sur le processeur.", self.device_label, type(exc).__name__, exc
        )
        self._model = self._model.to("cpu")
        self._voices = {k: (c.to("cpu"), s) for k, (c, s) in self._voices.items()}
        self._guides = {k: (tuple(x.cpu() if hasattr(x, "cpu") else x for x in g), n)
                        for k, (g, n) in self._guides.items()}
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
            self._with_cpu_fallback(lambda: self._get_cond(voice))

    def forget_voice(self, voice: Voice) -> None:
        prefix = str(voice.folder)
        self._voices.pop(prefix, None)
        for key in [k for k in self._guides if k.startswith(prefix + "#")]:
            self._guides.pop(key, None)

    # ------------------------------------------------------------------ synthèse
    def synthesize(
        self, text: str, voice: Voice, speed: float = 1.0, temperature: float = 0.8,
        styles: list[str] | None = None, get_voice=None, expressiveness: float = 0.5,
    ) -> np.ndarray:
        """Retourne un signal float32 mono à 24 kHz.

        text peut contenir des balises : « (fear) j'ai peur (fart) (vox:bob) (lang:en) hello ».
        styles : variations appliquées dès le début du texte. get_voice(nom) -> Voice | None
        sert aux balises (vox:...) ; une voix introuvable laisse la voix du message.
        expressiveness : intensité du jeu de la voix normale (0,25 calme .. 1 très vivant).
        """
        segs = styles_mod.segments(text, styles or [])
        with self._lock:
            self.load()
            pieces = self._with_cpu_fallback(
                lambda: self._synthesize(segs, voice, temperature, expressiveness, get_voice)
            )
        # Vitesse et effets sonores hors du verrou : la synthèse suivante peut commencer.
        out = []
        for audio, keys in pieces:
            audio = time_stretch(audio, styles_mod.effective_speed(speed, keys))
            if keys:
                audio = styles_mod.apply_effects(audio, SAMPLE_RATE, keys)
            out.append(audio)
        if not out:
            return np.zeros(int(SAMPLE_RATE * 0.15), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)

    def _synthesize(
        self, segs, voice: Voice, temperature: float, expressiveness: float, get_voice=None
    ) -> list[tuple[np.ndarray, tuple[str, ...]]]:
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
        groups: list[tuple[list[np.ndarray], tuple[str, ...]]] = []
        for seg in segs:
            # Une émotion ne s'applique qu'à la parole ; les effets (écho...) aussi au bruitage.
            keys_for = seg.styles
            if seg.kind == "sound":
                keys_for = tuple(k for k in seg.styles if not styles_mod.STYLES[k].emotion)
            if not groups or groups[-1][1] != keys_for:
                groups.append(([], keys_for))
            parts, keys = groups[-1]
            if seg.kind == "sound":
                parts.extend([sounds.make_sound(seg.value, SAMPLE_RATE), silence])
                continue
            if not re.search(r"\w", seg.value):  # ponctuation seule entre deux balises
                continue
            v = voice_for(seg.voice)
            cond = self._get_cond(v)  # en cache après la première fois
            guide, origin = self._emotion_guide(v, cond, keys)
            params = styles_mod.generation_params(temperature, expressiveness, keys, origin)
            guidance, variant = params.pop("guidance"), params.pop("variant")
            text = styles_mod.apply_text(seg.value, keys)
            lang = seg.lang or v.language
            for chunk in split_text(text):
                if guide is not None and guide[2] is not None and guidance > 0:
                    wav = self._model.generate_guided(
                        chunk, model_language(lang), cond, guide, variant=variant, guidance=guidance,
                        rng=self._rng, **params
                    )
                else:
                    wav = self._model.generate(chunk, model_language(lang), cond, rng=self._rng, **params)
                parts.extend([np.asarray(wav, dtype=np.float32), silence])
        return [(np.concatenate(p), k) for p, k in groups if p]
