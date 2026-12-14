"""Moteur TTS : clonage de voix en local, avec trois moteurs au choix voix par voix.

- « léger » : Qwen3-TTS 0.6B compressé (licence Apache 2.0), dans un programme à part ;
- « expressif » : VoxCPM2 (licence Apache 2.0), émotions jouées à la demande ;
- « classique » : XTTS-v2 (Coqui), le moteur des versions 0.1 à 0.2, parfois plus fidèle
  au timbre (voix de dessin animé...). Chargé seulement si une voix l'utilise.

Les émotions sont jouées par le modèle lui-même (voir expressive.py, classic.py et styles.py) :
aucun traitement du son n'est appliqué aux émotions. Seuls les effets demandés
explicitement ((robot), (demon), (helium), (radio), (echo)) modifient le son.
"""

from __future__ import annotations

import gc
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np

from . import accel, download, light, mix, styles as styles_mod
from .classic import COND_SECONDS
from .classic import SR as CLASSIC_SR
from .expressive import DEVICES as EXPRESSIVE_DEVICES
from .expressive import MODEL_FILES, OUTPUT_SR, REPO_ID, REQUIRED_FILES, REVISION, SR, model_language
from .paths import ASSETS_DIR, MODELS_DIR
from .voices import ENGINE_CLASSIC, ENGINE_EXPRESSIVE, ENGINE_LIGHT, Voice, remove_tree

log = logging.getLogger(__name__)

SAMPLE_RATE = OUTPUT_SR  # son produit par l'appli (le classique, à 24 kHz, est converti)
CACHE_VERSION = 3  # 1 = XTTS (latents.pt), 2 = Chatterbox, 3 = VoxCPM2 (voix.pt)
IDLE_SECONDS = 300  # un moteur qui n'a pas servi depuis peut laisser sa place au moteur léger
PAUSE_SECONDS = 0.15  # silence après chaque morceau de phrase
END_SECONDS = 0.25    # silence ajouté à la toute fin : la sortie audio peut couper les dernières ms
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


MODEL_DIR = MODELS_DIR / "voxcpm2"
OLD_MODEL_DIR = MODELS_DIR / "chatterbox"  # ancien moteur expressif (0.3.0)


def ensure_model_downloaded() -> Path:
    """Télécharge le modèle (~5 Go) dans data/models/voxcpm2 s'il n'y est pas déjà."""
    if not all((MODEL_DIR / f).exists() for f in REQUIRED_FILES):
        download.fetch_all(download.huggingface_url(REPO_ID, REVISION), MODEL_FILES, MODEL_DIR)
        log.info("Modèle téléchargé dans %s", MODEL_DIR)
    return MODEL_DIR


def remove_old_model() -> None:
    """Le modèle de l'ancien moteur expressif (~3 Go) ne sert plus, une fois le nouveau chargé."""
    if OLD_MODEL_DIR.is_dir():
        if remove_tree(OLD_MODEL_DIR):
            log.info("Ancien modèle expressif supprimé : %s", OLD_MODEL_DIR)
        else:
            log.warning("Ancien modèle expressif non supprimé : %s", OLD_MODEL_DIR)


def bundled_emotion_file(prompt: str, gender: str, folder: str = "") -> Path | None:
    """Extrait d'acteur fourni avec l'appli pour une émotion (voix d'homme « m » ou de femme « f »).
    folder="neutral" : le même acteur qui parle normalement (le moteur classique compare les deux)."""
    base = EMOTIONS_DIR / folder if folder else EMOTIONS_DIR
    for g in (gender, "f" if gender == "m" else "m"):
        for ext in ("ogg", "flac", "wav"):
            p = base / f"{prompt}_{g}.{ext}"
            if p.exists():
                return p
    return None


def upsample(audio: np.ndarray) -> np.ndarray:
    """Son du moteur classique (24 kHz) -> SAMPLE_RATE."""
    if audio.size < 2:
        return audio
    import librosa

    return librosa.resample(audio, orig_sr=CLASSIC_SR, target_sr=SAMPLE_RATE).astype(np.float32)


def time_stretch(audio: np.ndarray, speed: float) -> np.ndarray:
    """Vitesse réglée par le streamer (le modèle parle à son rythme naturel)."""
    if abs(speed - 1.0) < 0.02 or audio.size < 2048:
        return audio
    import librosa

    return librosa.effects.time_stretch(audio.astype(np.float32), rate=speed).astype(np.float32)


class Cancelled(Exception):
    """Synthèse abandonnée : le message a été passé (!ttsskip) ou la file vidée."""


# ---------------------------------------------------------------------------- choix du moteur
def resolve_engine(code: str, classic_allowed: bool = True) -> str:
    """Moteur qui fait vraiment parler une voix réglée sur `code`.

    Seule règle de choix de l'application : un moteur dont la licence n'a pas été acceptée
    laisse sa place à l'expressif, comme un moteur inconnu (fiche écrite par une version plus
    récente, par exemple)."""
    kind = BACKENDS.get(code)
    if kind is None or (kind.needs_license and not classic_allowed):
        return ENGINE_EXPRESSIVE
    return code


# Ordre de chargement au lancement (le léger d'abord : c'est le plus rapide à être prêt).
LOAD_ORDER = (ENGINE_LIGHT, ENGINE_CLASSIC, ENGINE_EXPRESSIVE)


def engines_for(voice_engines, classic_allowed: bool = True) -> list[str]:
    """Moteurs à garder chargés pour ces voix (le léger s'il n'y en a aucune)."""
    used = {resolve_engine(e, classic_allowed) for e in voice_engines} or {ENGINE_LIGHT}
    order = [e for e in LOAD_ORDER if e in BACKENDS] + [e for e in BACKENDS if e not in LOAD_ORDER]
    return [e for e in order if e in used]


# ---------------------------------------------------------------------------- analyses en mémoire
def files_signature(paths, created: float | None = None) -> tuple:
    """Ce qui identifie des extraits : l'incarnation de la voix (date de création), puis chaque
    fichier avec sa date de modification et sa taille. Un extrait nettoyé, remplacé ou une voix
    supprimée puis recréée sous le même nom ne donnent jamais la même signature."""
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((Path(p).name, st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((Path(p).name, None, None))
    return (created, tuple(out))


class MemoryCache:
    """Analyses de voix gardées en mémoire, chacune avec la signature des extraits d'où elle vient.

    Clés : dossier de la voix, suivi de « #émotion » pour ses extraits d'émotion. Le verrou est
    court et propre au cache : l'interface peut oublier une voix pendant qu'une synthèse, sous le
    verrou du moteur, range d'autres analyses."""

    def __init__(self):
        self._items: dict[str, tuple[object, tuple]] = {}
        self._lock = threading.Lock()

    def get(self, key: str, signature: tuple):
        with self._lock:
            item = self._items.get(key)
        return item[0] if item is not None and item[1] == signature else None

    def put(self, key: str, value, signature: tuple) -> None:
        with self._lock:
            self._items[key] = (value, signature)

    def forget(self, folder: str) -> None:
        with self._lock:
            for key in [k for k in self._items if k == folder or k.startswith(folder + "#")]:
                del self._items[key]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._items)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def _voice_key(voice: Voice, style: str | None = None) -> str:
    return f"{voice.folder}#{style}" if style else str(voice.folder)


def _own_emotion(voice: Voice, keys) -> tuple[str, list[str]] | None:
    """Première émotion demandée pour laquelle la voix a ses propres extraits."""
    for style in styles_mod.get_styles(keys):
        if style.emotion:
            own = voice.style_samples(style.key)
            if own:
                return style.key, own
    return None


def _load_samples(paths: list[str]) -> list[np.ndarray]:
    from .audio_io import load_mono

    return [load_mono(p, SR) for p in paths]


# ---------------------------------------------------------------------------- moteurs
class Backend(Protocol):
    """Ce qu'un moteur de voix fournit à TTSEngine (voir ARCHITECTURE.md, « Ajouter un moteur »).

    Toutes les méthodes sont appelées sous le verrou du moteur, sauf forget()."""

    code: str
    vram_needed: float        # Go à avoir de libre sur la carte avant de le charger
    needs_license: bool       # licence à accepter (sinon : voix lues par l'expressif)
    follows_card: bool        # modèle PyTorch : suit le repli commun sur le processeur
    patient: bool             # ne retire de la carte qu'un moteur inutilisé depuis IDLE_SECONDS
    max_chars: int            # longueur des morceaux de texte demandés au modèle
    own_errors: tuple         # pannes qu'il gère lui-même : pas de repli commun sur le processeur
    model: object | None

    def load(self): ...
    def unload(self) -> None: ...
    def on_card(self) -> bool: ...
    def to_cpu(self) -> None: ...
    def prepare(self, voice: Voice) -> None: ...
    def speak(self, voice: Voice, chunks, lang: str | None, keys, temperature: float): ...
    def forget(self, folder: str) -> None: ...
    def close(self) -> None: ...


class TorchBackend:
    """Socle des moteurs PyTorch chargés dans l'appli (expressif, classique)."""

    vram_needed = 1.0
    needs_license = False
    follows_card = True
    patient = False
    max_chars = 250
    own_errors: tuple = ()

    def __init__(self, host: "TTSEngine"):
        self.host = host
        self.model = None

    def unload(self) -> None:
        self.model = None

    def on_card(self) -> bool:
        return self.model is not None

    def to_cpu(self) -> None:
        if self.model is None:
            return
        try:
            self.model = self.model.to("cpu")
        except Exception as exc:  # pilote redémarré : ce qui était sur la carte est perdu
            log.warning("Modèle perdu avec la carte (%s) : il sera relu sur le disque.", exc)
            self.model = None

    def close(self) -> None:
        pass


class ExpressiveBackend(TorchBackend):
    """VoxCPM2 (expressive.py). Référence de la voix gardée dans voix.pt."""

    code = ENGINE_EXPRESSIVE
    vram_needed = 1.3

    def __init__(self, host: "TTSEngine"):
        super().__init__(host)
        self.conds = MemoryCache()   # voix -> VoiceCond
        self.guides = MemoryCache()  # voix#émotion -> VoiceCond de son extrait d'émotion

    def load(self):
        if self.model is not None:
            return self.model
        host = self.host
        host._prepare_device()
        host._make_room(self.code)
        import torch

        from .expressive import ExpressiveModel

        model_dir = ensure_model_downloaded()
        device = host.device
        if device not in EXPRESSIVE_DEVICES:  # le moteur classique, lui, reste sur le GPU
            log.warning("Le moteur expressif ne sait pas utiliser %s : il tourne sur le processeur.",
                        host.device_label)
            device = "cpu"
        log.info("Chargement du moteur expressif sur %s...", accel.describe(torch, device))
        self.model = ExpressiveModel(model_dir, device)  # si la carte refuse : voir _with_cpu_fallback
        log.info("Moteur expressif chargé.")
        host._last_used[self.code] = time.monotonic()
        remove_old_model()
        return self.model

    def cond(self, voice: Voice):
        import torch

        from .expressive import VoiceCond

        key, signature = _voice_key(voice), files_signature(voice.sample_paths, voice.created)
        cond = self.conds.get(key, signature)
        if cond is not None:
            return cond
        path = voice.cond_path
        if path.exists():
            try:
                # weights_only : un dossier de voix reçu d'ailleurs ne peut pas exécuter de code.
                data = torch.load(path, map_location="cpu", weights_only=True)
                if data.get("version") == CACHE_VERSION and data.get("samples") == voice.samples:
                    cond = VoiceCond.from_state(data["state"])
                    self.conds.put(key, cond, signature)
                    return cond
            except Exception as exc:  # cache corrompu : on recalcule
                log.warning("Cache de voix ignoré (%s)", exc)
        log.info("Analyse de la voix « %s » (timbre et intonations)...", voice.name)
        cond = self.model.analyze_voice(_load_samples(voice.sample_paths))
        torch.save({"version": CACHE_VERSION, "samples": list(voice.samples), "state": cond.state()}, path)
        self.conds.put(key, cond, signature)
        return cond

    def emotion_cond(self, voice: Voice, cond, keys):
        """Référence de la voix pour cette émotion : l'extrait fourni par le streamer où la
        voix la joue elle-même, sinon la référence habituelle."""
        found = _own_emotion(voice, keys)
        if found is None:
            return cond
        style, own = found
        key, signature = _voice_key(voice, style), files_signature(own, voice.created)
        guide = self.guides.get(key, signature)
        if guide is None:
            emotion = np.concatenate(_load_samples(own))
            guide = self.model.emotion_voice(emotion, _load_samples(voice.sample_paths))
            self.guides.put(key, guide, signature)
        return guide

    def prepare(self, voice: Voice) -> None:
        self.load()
        self.cond(voice)

    def speak(self, voice: Voice, chunks, lang, keys, temperature):
        self.load()
        cond = self.emotion_cond(voice, self.cond(voice), keys)  # en cache après la première fois
        instruction = styles_mod.instruction(keys, model_language(lang))
        for chunk in chunks:
            yield np.asarray(self.model.generate(chunk, cond, instruction), dtype=np.float32)

    def forget(self, folder: str) -> None:
        self.conds.forget(folder)
        self.guides.forget(folder)


class ClassicBackend(TorchBackend):
    """XTTS-v2 (classic.py), licence non commerciale. Analyses gardées dans latents.pt."""

    code = ENGINE_CLASSIC
    vram_needed = 1.2
    needs_license = True
    max_chars = 220

    def __init__(self, host: "TTSEngine"):
        super().__init__(host)
        self.latents = MemoryCache()  # voix, voix#émotion, asset#... -> (latent de ton, timbre)
        self.pitches = MemoryCache()  # voix -> hauteur moyenne

    def load(self):
        """Charge XTTS-v2 (télécharge ~1,8 Go la première fois) pour les voix « classique »."""
        if self.model is not None:
            return self.model
        host = self.host
        host._prepare_device()
        host._make_room(self.code)
        from . import classic

        model_dir = classic.ensure_model_downloaded()
        log.info("Chargement du moteur classique sur %s...", host.device_label)
        self.model = classic.ClassicModel(model_dir, host.device)  # voir _with_cpu_fallback
        log.info("Moteur classique chargé.")
        host._last_used[self.code] = time.monotonic()
        return self.model

    def unload(self) -> None:
        self.model = None
        self.latents.clear()

    def to_cpu(self) -> None:
        super().to_cpu()
        self.latents.clear()  # sur la carte : relus sur le disque, à côté des extraits

    def latent(self, key: str, paths: list[str], cache: Path | None, created: float | None = None):
        """(latent de ton, empreinte de timbre) d'extraits, en mémoire et sur disque."""
        import torch

        names = [Path(p).name for p in paths]
        signature = files_signature(paths, created)
        lat = self.latents.get(key, signature)
        if lat is not None:
            return lat
        if cache is not None and cache.exists():
            try:
                # weights_only : voir ExpressiveBackend.cond
                data = torch.load(cache, map_location="cpu", weights_only=True)
                if (data.get("samples") == names and "spk" in data
                        and data.get("seconds") == COND_SECONDS):  # sinon : calculé sur 30 s avant la 0.3.1
                    lat = (data["gpt"].to(self.host.device), data["spk"].to(self.host.device))
            except Exception as exc:
                log.warning("Cache de voix ignoré (%s)", exc)
        if lat is None:
            gpt, spk = self.model.latents(paths)
            lat = (gpt, spk)
            if cache is not None:
                torch.save({"samples": names, "seconds": COND_SECONDS, "gpt": gpt.cpu(), "spk": spk.cpu()}, cache)
        self.latents.put(key, lat, signature)
        return lat

    def voice_latents(self, voice: Voice):
        self.load()
        log.info("Voix « %s » : moteur classique.", voice.name)
        return self.latent(_voice_key(voice), voice.sample_paths, voice.latents_path, voice.created)

    def emotion(self, voice: Voice, keys, gpt):
        """Latent de ton pour la première émotion demandée.

        Extrait fourni pour la voix : son latent remplace celui de la voix. Sinon, on ajoute
        au latent de la voix l'écart entre un acteur qui joue l'émotion et le même acteur
        neutre : le ton change, le timbre reste celui de la voix. La hauteur de la voix (choix
        de l'acteur, homme ou femme) n'est analysée que dans ce dernier cas : plus d'une seconde
        au premier message d'une voix, pour rien sur une phrase neutre."""
        for style in styles_mod.get_styles(keys):
            if not style.emotion:
                continue
            own = voice.style_samples(style.key)
            if own:
                return self.latent(_voice_key(voice, style.key), own,
                                   voice.style_dir(style.key) / "latents.pt", voice.created)[0]
            gender = "m" if 0 < self.pitch(voice) < 165 else "f"
            prompt = style.prompt or style.key
            asset = bundled_emotion_file(prompt, gender)
            neutral = bundled_emotion_file(prompt, asset.stem[-1], "neutral") if asset else None
            if asset is None or neutral is None:
                return gpt
            emo = self.latent(f"asset#{asset.name}", [str(asset)], None)[0]
            neu = self.latent(f"asset#neutral/{neutral.name}", [str(neutral)], None)[0]
            return gpt + style.classic_strength * (emo - neu)
        return gpt

    def pitch(self, voice: Voice) -> float:
        """Hauteur moyenne de la voix (choisit un acteur homme ou femme pour les émotions)."""
        key, signature = _voice_key(voice), files_signature(voice.sample_paths, voice.created)
        pitch = self.pitches.get(key, signature)
        if pitch is None:
            from .expressive import median_pitch

            try:
                pitch = float(median_pitch(np.concatenate(_load_samples(voice.sample_paths[:3]))[: SR * 30], SR))
            except Exception:
                pitch = 0.0
            self.pitches.put(key, pitch, signature)
        return pitch

    def prepare(self, voice: Voice) -> None:
        self.voice_latents(voice)

    def speak(self, voice: Voice, chunks, lang, keys, temperature):
        gpt, spk = self.voice_latents(voice)  # en cache après la première fois
        gpt = self.emotion(voice, keys, gpt)
        temp = styles_mod.classic_temperature(temperature)
        for chunk in chunks:
            yield upsample(np.asarray(self.model.speak(chunk, lang, gpt, spk, temperature=temp), dtype=np.float32))

    def forget(self, folder: str) -> None:
        self.latents.forget(folder)
        self.pitches.forget(folder)


class LightBackend:
    """Qwen3-TTS dans llama-server (light.py) : un programme à part, qui gère lui-même ses pannes
    de carte (il redémarre sur le processeur sans toucher aux autres moteurs)."""

    code = ENGINE_LIGHT
    vram_needed = 1.0
    needs_license = False
    follows_card = False
    patient = True
    max_chars = 250
    own_errors = (light.LightError,)

    def __init__(self, host: "TTSEngine"):
        self.host = host
        self.model = None
        self.refs = MemoryCache()  # voix, voix#émotion -> extrait de référence (wav en octets)

    def load(self):
        """Démarre Qwen3-TTS (télécharge ~870 Mo la première fois) pour les voix « léger »."""
        host = self.host
        if self.model is not None and self.model.cpu and host.requested_device != "cpu":
            if self.model.retry.ready():  # carte pleine ou en panne tout à l'heure
                if host._make_room(self.code):
                    self.model.try_card()
                else:
                    self.model.retry.postpone()
        if self.model is None:
            host._prepare_device()
            server, model_dir = light.ensure_runtime_downloaded(), light.ensure_model_downloaded()
            log.info("Chargement du moteur léger...")
            cpu = host.requested_device == "cpu"
            if not cpu and not host._make_room(self.code):
                log.warning("Carte graphique pleine : le moteur léger démarre sur le processeur.")
                cpu = True
            self.model = light.LightModel(server, model_dir, cpu=cpu)
            if cpu:
                self.model.retry.postpone()
            log.info("Moteur léger chargé (%s).", "processeur" if self.model.cpu else "carte graphique")
        return self.model

    def unload(self) -> None:
        model, self.model = self.model, None
        if model is not None:
            model.close()

    def close(self) -> None:
        if self.model is not None:
            self.model.close()

    def on_card(self) -> bool:
        return self.model is not None and not self.model.cpu

    def to_cpu(self) -> None:
        pass  # jamais appelé : follows_card est faux

    def ref(self, voice: Voice, keys=()) -> bytes:
        """Extrait que le modèle imite : celui de l'émotion demandée si la voix en a un, sinon la voix.

        Le choisir prend plusieurs secondes (analyse de chaque passage de 15 s) : il est gardé
        dans le dossier de la voix (REF_FILE), avec la signature des extraits d'où il vient."""
        found = _own_emotion(voice, keys)
        key, paths = (_voice_key(voice, found[0]), found[1]) if found else (_voice_key(voice), voice.sample_paths)
        folder = voice.style_dir(found[0]) if found else voice.folder
        signature = files_signature(paths, voice.created)
        ref = self.refs.get(key, signature)
        if ref is None:
            ref = _read_ref(folder / REF_FILE, signature)
            if ref is None:
                ref = light.reference(_load_samples(paths), calm=found is None)
                _write_ref(folder / REF_FILE, ref, signature)
            self.refs.put(key, ref, signature)
        return ref

    def say(self, text: str, lang: str | None, ref: bytes) -> np.ndarray:
        try:
            return self.load().speak(text, lang, ref)
        except light.LightError:
            if light.installed():
                raise
            log.warning("Moteur léger incomplet (fichiers effacés, antivirus...) : réinstallation.")
            if self.model is not None:
                self.host._unload(self.code)
            return self.load().speak(text, lang, ref)

    def prepare(self, voice: Voice) -> None:
        self.load()
        self.ref(voice)

    def speak(self, voice: Voice, chunks, lang, keys, temperature):
        ref = self.ref(voice, keys)
        for chunk in chunks:
            yield upsample(self.say(chunk, lang, ref))

    def forget(self, folder: str) -> None:
        self.refs.forget(folder)


REF_FILE = "leger.npz"  # extrait imité par le moteur léger (pas « .wav » : ce n'est pas un extrait de la voix)
REF_VERSION = 1


def _read_ref(path: Path, signature: tuple) -> bytes | None:
    """Extrait imité gardé sur disque, s'il vient bien de ces extraits-là."""
    import json

    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != REF_VERSION or str(data["signature"]) != json.dumps(signature):
                return None
            return data["wav"].tobytes()
    except FileNotFoundError:
        return None
    except Exception as exc:  # fichier abîmé : recalculé
        log.warning("Extrait imité ignoré (%s)", exc)
        return None


def _write_ref(path: Path, ref: bytes, signature: tuple) -> None:
    import json

    from .paths import retry

    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as out:
            np.savez(out, version=REF_VERSION, signature=json.dumps(signature),
                     wav=np.frombuffer(ref, dtype=np.uint8))
        retry(lambda: tmp.replace(path))  # tout ou rien
    except OSError as exc:  # dossier en lecture seule, disque plein : il sera recalculé
        log.warning("Extrait imité non gardé (%s)", exc)
        tmp.unlink(missing_ok=True)


# Moteurs connus, dans l'ordre où ils laissent leur place sur la carte graphique (le léger en
# dernier). Un nouveau moteur s'ajoute ici (et dans voices.ENGINES pour être proposé).
BACKENDS: dict[str, type] = {
    ENGINE_EXPRESSIVE: ExpressiveBackend,
    ENGINE_CLASSIC: ClassicBackend,
    ENGINE_LIGHT: LightBackend,
}


class TTSEngine:
    """Coordonne les moteurs : choix du moteur de chaque voix, verrou, place sur la carte
    graphique, repli sur le processeur et retour sur la carte. Le travail propre à chaque moteur
    (chargement, analyse des voix, synthèse, caches) est dans son Backend."""

    def __init__(self, device: str = "auto"):
        self.requested_device = device
        self.device = "cpu"
        self.device_label = accel.describe(None, "cpu")
        self._lock = threading.RLock()
        self.backends: dict[str, Backend] = {code: kind(self) for code, kind in BACKENDS.items()}
        self._last_used: dict[str, float] = {}  # moteur -> dernière phrase, ou chargement
        self._device_ready = False
        self._card: str | None = None  # carte graphique mise de côté après une panne
        self._card_retry = accel.CardRetry()
        self._odd_errors = 0  # erreurs de calcul sans cause claire, à la suite
        # Licence du moteur classique (non commerciale) acceptée : sinon, voix en expressif.
        self.classic_allowed = True
        # Appelé (avec le nouveau libellé) si le GPU échoue, et quand on y revient.
        self.on_device_change = None

    # Modèles de chaque moteur, sous leur ancien nom (tests, compatibilité).
    _model = property(lambda self: self.backends[ENGINE_EXPRESSIVE].model,
                      lambda self, m: setattr(self.backends[ENGINE_EXPRESSIVE], "model", m))
    _classic = property(lambda self: self.backends[ENGINE_CLASSIC].model,
                        lambda self, m: setattr(self.backends[ENGINE_CLASSIC], "model", m))
    _light = property(lambda self: self.backends[ENGINE_LIGHT].model,
                      lambda self, m: setattr(self.backends[ENGINE_LIGHT], "model", m))

    @property
    def lock(self):
        """À prendre pour changer les extraits d'une voix : aucune synthèse ne les lit alors."""
        return self._lock

    @property
    def loaded(self) -> bool:
        """Au moins un moteur est chargé."""
        return any(b.model is not None for b in self.backends.values())

    def is_loaded(self, engine: str = ENGINE_EXPRESSIVE) -> bool:
        backend = self.backends.get(engine) or self.backends[ENGINE_EXPRESSIVE]
        return backend.model is not None

    def engine_for(self, voice: Voice) -> str:
        """Moteur qui fait parler cette voix (voir resolve_engine)."""
        return resolve_engine(voice.engine, self.classic_allowed)

    def engines_for(self, voices) -> list[str]:
        """Moteurs à garder chargés pour ces voix."""
        return engines_for([v.engine for v in voices], self.classic_allowed)

    def uses_classic(self, voice: Voice) -> bool:
        """Moteur classique pour cette voix (si sa licence a été acceptée)."""
        return self.engine_for(voice) == ENGINE_CLASSIC

    def _backend(self, voice: Voice) -> Backend:
        return self.backends[self.engine_for(voice)]

    def _prepare_device(self) -> None:
        if self._device_ready:
            return
        # Les bibliothèques des moteurs n'ont pas à utiliser un jeton Hugging Face du PC.
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        accel.prepare_environment()
        accel.keep_full_speed()
        import torch

        self.device = accel.pick_device(torch, self.requested_device)
        self.device_label = accel.describe(torch, self.device)
        self._device_ready = True

    def close(self) -> None:
        """À la fermeture de l'appli : arrête le programme du moteur léger."""
        for backend in self.backends.values():
            backend.close()

    def load(self, engines=(ENGINE_EXPRESSIVE,)) -> str:
        """Charge les moteurs demandés (téléchargés la première fois). Retourne le périphérique."""
        with self._lock:
            for engine in engines:
                backend = self.backends[engine]
                if backend.follows_card:
                    self._with_cpu_fallback(backend.load)
                else:
                    backend.load()
            return self.device

    def load_light(self):
        """Démarre le moteur léger, ou le ramène sur la carte si elle a de nouveau de la place."""
        with self._lock:
            return self.backends[ENGINE_LIGHT].load()

    def _unload(self, engine: str) -> None:
        """Retire un moteur de la mémoire ; il sera rechargé si une voix en a besoin."""
        self.backends[engine].unload()
        gc.collect()
        if "torch" in sys.modules:
            accel.release_memory(sys.modules["torch"], self.device)

    def _free_memory(self) -> float | None:
        import torch

        return accel.free_memory(torch, self.device)

    def _make_room(self, engine: str) -> bool:
        """Libère la carte graphique avant d'y charger `engine`. Retourne False s'il n'y tient pas.

        Les moteurs laissent leur place dans l'ordre de BACKENDS : les gros se remplacent l'un
        l'autre, et n'arrêtent le léger (0,8 Go) que si ça ne suffit pas. Un moteur « patient »
        (le léger) ne retire qu'un moteur inutilisé depuis IDLE_SECONDS : un chat qui alterne les
        voix rechargerait sinon plusieurs Go à chaque message."""
        needed = self.backends[engine].vram_needed
        for other in (*self.backends, None):
            free = self._free_memory()
            if free is None or free >= needed:
                return True
            if other in (None, engine) or not self.is_loaded(other):
                continue
            if not self.backends[other].on_card():
                continue  # il n'occupe pas la carte
            if (self.backends[engine].patient
                    and time.monotonic() - self._last_used.get(other, float("-inf")) < IDLE_SECONDS):
                continue
            log.info("Mémoire graphique juste (%.1f Go libres) : moteur %s déchargé.", free, other)
            self._unload(other)
        return False

    def release_unused(self, engines_in_use) -> None:
        """Décharge les moteurs qui ne servent plus à aucune voix. engines_in_use() donne ceux qui
        servent : appelé une fois le moteur libre, au cas où une voix aurait changé entre-temps."""
        with self._lock:
            used = engines_in_use()
            for engine in self.backends:
                if engine not in used and self.is_loaded(engine):
                    log.info("Plus aucune voix n'utilise le moteur %s : il est déchargé.", engine)
                    self._unload(engine)

    # ------------------------------------------------------------------ carte graphique
    def _set_device(self, device: str) -> None:
        self.device = device
        self.device_label = accel.describe(sys.modules.get("torch"), device)
        if self.on_device_change:
            self.on_device_change(self.device_label)

    def _fall_back_to_cpu(self) -> None:
        self._card = self.device
        for backend in self.backends.values():
            if backend.follows_card:
                backend.to_cpu()
        self._set_device("cpu")

    def _back_to_card(self, voice: Voice) -> None:
        """Après une panne, réessaie la carte de temps en temps : un jeu fermé ou un pilote
        remis d'aplomb ne doivent pas laisser la synthèse lente jusqu'à la relance de l'appli."""
        backend = self._backend(voice)
        if self._card is None or not backend.follows_card or not self._card_retry.ready():
            return
        free = accel.free_memory(sys.modules.get("torch"), self._card)
        if free is not None and free < backend.vram_needed:
            self._card_retry.postpone()
            return
        log.info("Nouvel essai de la carte graphique.")
        for code, other in self.backends.items():
            if other.follows_card and other.model is not None:
                self._unload(code)  # rechargé sur la carte quand une voix en a besoin
        card, self._card = self._card, None
        self._set_device(card)

    def _is_card_failure(self, exc: Exception) -> bool:
        """Vrai si l'erreur vient de la carte : on finit alors sur le processeur, pour un temps.

        Une erreur de calcul inconnue (pilotes AMD et Intel surtout) ne compte qu'à la deuxième
        d'affilée : la première peut venir du message lui-même."""
        problem = accel.card_problem(exc)
        self._odd_errors = self._odd_errors + 1 if problem == "inconnue" else 0
        if problem == "non" or (problem == "inconnue" and self._odd_errors < 2):
            return False
        self._odd_errors = 0
        self._card_retry.failed(for_good=problem == "absente")
        return True

    def _own_errors(self) -> tuple:
        return tuple(e for b in self.backends.values() for e in b.own_errors)

    def _worked(self) -> None:
        self._odd_errors = 0
        if self.device != "cpu":
            self._card_retry.worked()

    def _goes_to_cpu(self, exc: Exception) -> bool:
        """Vrai si cette erreur fait passer les moteurs PyTorch sur le processeur."""
        if isinstance(exc, (Cancelled, *self._own_errors())):
            return False  # le léger a déjà essayé le processeur ; les autres moteurs restent sur la carte
        if self.device == "cpu" or not self._is_card_failure(exc):
            return False
        log.warning("Échec sur %s (%s: %s) : passage sur le processeur.",
                    self.device_label, type(exc).__name__, exc)
        return True

    def _with_cpu_fallback(self, fn):
        try:
            result = fn()
            self._worked()
            return result
        except Exception as exc:
            if not self._goes_to_cpu(exc):
                raise
        # Hors du « except » : l'erreur ne retient plus ce qui occupait la carte.
        self._fall_back_to_cpu()
        return fn()

    # ------------------------------------------------------------------ voix
    def prepare_voice(self, voice: Voice) -> None:
        """Charge le moteur de la voix et l'analyse (gardée en cache pour ses phrases)."""
        with self._lock:
            backend = self._backend(voice)
            if not backend.follows_card:
                backend.prepare(voice)
                return
            self._back_to_card(voice)
            self._with_cpu_fallback(lambda: backend.prepare(voice))

    def forget_voice(self, voice: Voice) -> None:
        """Oublie les analyses d'une voix en mémoire. Sans le verrou : appelable depuis l'interface
        pendant une synthèse. Les analyses sont de toute façon liées aux fichiers (files_signature) :
        ceci ne fait que rendre la mémoire plus tôt."""
        folder = str(voice.folder)
        for backend in self.backends.values():
            backend.forget(folder)

    # ------------------------------------------------------------------ synthèse
    def synthesize(
        self, text: str, voice: Voice, speed: float = 1.0, temperature: float = 0.8,
        styles: list[str] | None = None, get_voice=None, cancelled=None,
    ) -> np.ndarray:
        """Retourne un signal float32 mono à 48 kHz (SAMPLE_RATE).

        text peut contenir des balises : « (fear) j'ai peur (fart) (vox:bob) (lang:en) hello ».
        styles : variations appliquées dès le début du texte. get_voice(nom) -> Voice | None
        sert aux balises (vox:...) ; une voix introuvable laisse la voix du message.
        temperature : moteur classique seulement.
        cancelled() -> bool est consulté entre deux phrases : vrai, la synthèse s'arrête (Cancelled).
        """
        segs = styles_mod.segments(text, styles or [])
        with self._lock:
            self._back_to_card(voice)
            pieces = self._with_cpu_fallback(
                lambda: self._synthesize(segs, voice, temperature, get_voice, cancelled)
            )
        # Vitesse et effets sonores hors du verrou : la synthèse suivante peut commencer.
        return self._finish(mix.assemble(pieces, speed, SAMPLE_RATE, time_stretch))

    @staticmethod
    def _finish(out: list[np.ndarray]) -> np.ndarray:
        if not out:
            return np.zeros(int(SAMPLE_RATE * PAUSE_SECONDS), dtype=np.float32)
        out.append(np.zeros(int(SAMPLE_RATE * END_SECONDS), dtype=np.float32))
        return np.concatenate(out).astype(np.float32)

    def stream(
        self, text: str, voice: Voice, speed: float = 1.0, temperature: float = 0.8,
        styles: list[str] | None = None, get_voice=None, cancelled=None,
    ):
        """Comme synthesize(), mais rend le son morceau par morceau (Piece), dès que chaque morceau
        de phrase est prêt : la lecture peut commencer avant la fin de la synthèse.

        Mis bout à bout, les morceaux donnent exactement le son de synthesize() : même découpage
        du texte, mêmes pauses, même vitesse. Un message avec un bruitage ou un effet sonore ((echo)...) se monte d'un seul tenant (le
        volume d'un bruitage dépend de la phrase d'après, un effet porte sur tout son groupe) : il
        sort en un seul morceau.

        Le verrou du moteur est tenu jusqu'au dernier morceau, comme pendant synthesize() : le
        générateur doit être lu jusqu'au bout, ou fermé, dans le fil qui l'a commencé."""
        segs = styles_mod.segments(text, styles or [])
        if not progressive(segs):
            yield Piece(self.synthesize(text, voice, speed, temperature, styles, get_voice, cancelled), 0, ())
            return
        emitted, produced = 0, False
        with self._lock:
            self._back_to_card(voice)
            while True:
                pieces = self._pieces(segs, voice, speed, temperature, get_voice, cancelled, skip=emitted)
                try:
                    for piece in pieces:
                        emitted += 1
                        produced = True
                        yield piece
                    self._worked()
                    break
                except Exception as exc:
                    if not self._goes_to_cpu(exc):
                        raise
                finally:
                    pieces.close()
                # Hors du « except » : l'erreur ne retient plus ce qui occupait la carte.
                # Les morceaux déjà rendus ne sont pas refaits.
                self._fall_back_to_cpu()
        if produced:
            yield Piece(np.zeros(int(SAMPLE_RATE * END_SECONDS), dtype=np.float32), 0, ())
        else:
            yield Piece(np.zeros(int(SAMPLE_RATE * PAUSE_SECONDS), dtype=np.float32), 0, ())

    def _plan(self, segs, voice: Voice, get_voice):
        """Texte de chaque morceau demandé aux modèles : [(segment, voix, texte, [morceaux])]."""
        voices: dict[str | None, Voice] = {None: voice}

        def voice_for(name):
            if name not in voices:
                found = get_voice(name) if get_voice else None
                if found is None:
                    log.warning("Voix introuvable : %s (voix du message utilisée)", name)
                voices[name] = found or voice
            return voices[name]

        plan = []
        for seg in segs:
            if seg.kind == "sound" or not re.search(r"\w", seg.value):  # ponctuation seule entre deux balises
                plan.append((seg, None, []))
                continue
            v = voice_for(seg.voice)
            text = styles_mod.apply_text(seg.value, seg.styles)
            plan.append((seg, v, split_text(text, self._backend(v).max_chars)))
        return plan

    def _speech(self, seg, v: Voice, chunks: list[str], temperature: float, cancelled):
        """Sons d'un segment de parole, un par morceau de texte."""
        def sentences():
            for chunk in chunks:
                if cancelled and cancelled():
                    raise Cancelled
                yield chunk

        backend = self._backend(v)
        self._last_used[backend.code] = time.monotonic()
        return backend.speak(v, sentences(), seg.lang or v.language, seg.styles, temperature)

    def _pieces(self, segs, voice: Voice, speed: float, temperature: float, get_voice, cancelled,
                skip: int = 0):
        """Morceaux d'un message sans bruitage ni effet, prêts à jouer. Même calcul que
        mix.assemble pour la voix (vitesse) et les pauses ; les `skip` premiers sont sautés."""
        plan = self._plan(segs, voice, get_voice)
        left = [len(c) for _, _, chunks in plan for c in chunks]
        silence = np.zeros(int(SAMPLE_RATE * PAUSE_SECONDS), dtype=np.float32)
        index = 0
        for seg, v, chunks in plan:
            if not chunks:
                continue
            todo = chunks[max(0, skip - index):]
            index += len(chunks) - len(todo)
            if not todo:
                continue
            rate = styles_mod.effective_speed(speed, seg.styles)
            for wav in self._speech(seg, v, todo, temperature, cancelled):
                audio = time_stretch(wav, rate) if mix.is_voice(wav) else wav[: int(wav.size / rate)]
                pause = silence[: int(silence.size / rate)]
                index += 1
                yield Piece(np.concatenate([audio, pause]).astype(np.float32), left[index - 1], tuple(left[index:]))

    def _synthesize(
        self, segs, voice: Voice, temperature: float, get_voice=None, cancelled=None
    ) -> list[tuple[list, tuple[str, ...]]]:
        """Synthèse brute. Les morceaux consécutifs de mêmes variations sont regroupés, pour
        que les effets (écho...) s'appliquent d'un seul tenant."""
        silence = np.zeros(int(SAMPLE_RATE * PAUSE_SECONDS), dtype=np.float32)
        groups: list[tuple[list[np.ndarray], tuple[str, ...]]] = []
        for seg, v, chunks in self._plan(segs, voice, get_voice):
            # Une émotion ne s'applique qu'à la parole ; les effets (écho...) aussi au bruitage.
            keys_for = seg.styles
            if seg.kind == "sound":
                keys_for = tuple(k for k in seg.styles if not styles_mod.STYLES[k].emotion)
            if not groups or groups[-1][1] != keys_for:
                groups.append(([], keys_for))
            parts, keys = groups[-1]
            if seg.kind == "sound":
                parts.append(mix.Sound(seg.value))  # tiré et placé par mix.assemble
                continue
            if not chunks:  # ponctuation seule entre deux balises
                continue
            for wav in self._speech(seg, v, chunks, temperature, cancelled):
                parts.extend([wav, silence])
        return [(p, k) for p, k in groups if p]


class Piece(NamedTuple):
    """Morceau d'un message, prêt à jouer (48 kHz) : `chars` caractères de texte, et la longueur
    de chacun des morceaux qui restent à fabriquer (`left`), pour estimer leur durée."""

    audio: np.ndarray
    chars: int
    left: tuple[int, ...]


def progressive(segs) -> bool:
    """Le message peut se jouer morceau par morceau : pas de bruitage, pas d'effet sonore."""
    for seg in segs:
        if seg.kind == "sound":
            return False
        if any(not s.emotion and s.effect is not None for s in styles_mod.get_styles(seg.styles)):
            return False
    return True
