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

import numpy as np

from . import accel, light, sounds, styles as styles_mod
from .classic import COND_SECONDS
from .classic import SR as CLASSIC_SR
from .expressive import DEVICES as EXPRESSIVE_DEVICES
from .expressive import MODEL_FILES, OUTPUT_SR, REPO_ID, REQUIRED_FILES, SR, model_language
from .i18n import tr
from .paths import ASSETS_DIR, MODELS_DIR
from .voices import ENGINE_CLASSIC, ENGINE_EXPRESSIVE, ENGINE_LIGHT, Voice, remove_tree

log = logging.getLogger(__name__)

SAMPLE_RATE = OUTPUT_SR  # son produit par l'appli (le classique, à 24 kHz, est converti)
CACHE_VERSION = 3  # 1 = XTTS (latents.pt), 2 = Chatterbox, 3 = VoxCPM2 (voix.pt)
# Mémoire graphique à avoir de libre avant de charger un moteur (Go).
VRAM_NEEDED = {ENGINE_EXPRESSIVE: 7.0, ENGINE_CLASSIC: 2.5, ENGINE_LIGHT: 1.0}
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
    if all((MODEL_DIR / f).exists() for f in REQUIRED_FILES):
        return MODEL_DIR
    from huggingface_hub import snapshot_download

    try:
        log.info("Téléchargement du modèle depuis huggingface.co/%s (~5 Go)...", REPO_ID)
        snapshot_download(REPO_ID, local_dir=str(MODEL_DIR), token=False, allow_patterns=list(MODEL_FILES))
    except Exception as exc:
        log.warning("Échec du téléchargement : %s", exc)
        raise RuntimeError(tr("Téléchargement du modèle impossible.") + f"\n{REPO_ID} : {exc}") from exc
    if not all((MODEL_DIR / f).exists() for f in REQUIRED_FILES):
        raise RuntimeError(tr("Téléchargement du modèle impossible.") + f"\n{REPO_ID} : fichiers manquants")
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


class TTSEngine:
    def __init__(self, device: str = "auto"):
        self.requested_device = device
        self.device = "cpu"
        self.device_label = accel.describe(None, "cpu")
        self._model = None
        self._lock = threading.RLock()
        self._voices: dict[str, tuple[object, list[str]]] = {}
        self._guides: dict[str, tuple[object, list[str]]] = {}
        self._classic = None  # moteur classique (XTTS), chargé à la demande
        self._classic_latents: dict[str, tuple[object, list[str]]] = {}
        self._pitches: dict[str, tuple[float, list[str]]] = {}
        self._light = None  # moteur léger (Qwen3-TTS), chargé à la demande
        self._light_refs: dict[str, tuple[bytes, list[str]]] = {}
        self._last_used: dict[str, float] = {}  # moteur -> dernière phrase, ou chargement
        self._device_ready = False
        self._card: str | None = None  # carte graphique mise de côté après une panne
        self._card_retry = accel.CardRetry()
        self._odd_errors = 0  # erreurs de calcul sans cause claire, à la suite
        # Licence du moteur classique (non commerciale) acceptée : sinon, voix en expressif.
        self.classic_allowed = True
        # Appelé (avec le nouveau libellé) si le GPU échoue, et quand on y revient.
        self.on_device_change = None

    @property
    def lock(self):
        """À prendre pour changer les extraits d'une voix : aucune synthèse ne les lit alors."""
        return self._lock

    @property
    def loaded(self) -> bool:
        """Au moins un moteur est chargé."""
        return any(m is not None for m in (self._model, self._classic, self._light))

    def is_loaded(self, engine: str = ENGINE_EXPRESSIVE) -> bool:
        return {ENGINE_CLASSIC: self._classic, ENGINE_LIGHT: self._light}.get(engine, self._model) is not None

    def uses_classic(self, voice: Voice) -> bool:
        """Moteur classique pour cette voix (si sa licence a été acceptée)."""
        return voice.is_classic and self.classic_allowed

    def _prepare_device(self) -> None:
        if self._device_ready:
            return
        # Un éventuel jeton Hugging Face invalide sur le PC ferait échouer le
        # téléchargement (erreur 401) : les modèles sont publics, on n'en envoie aucun.
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        accel.prepare_environment()
        accel.keep_full_speed()
        import torch

        self.device = accel.pick_device(torch, self.requested_device)
        self.device_label = accel.describe(torch, self.device)
        self._device_ready = True

    def close(self) -> None:
        """À la fermeture de l'appli : arrête le programme du moteur léger."""
        if self._light is not None:
            self._light.close()

    def load(self, engines=(ENGINE_EXPRESSIVE,)) -> str:
        """Charge les moteurs demandés (téléchargés la première fois). Retourne le périphérique."""
        with self._lock:
            for engine in engines:
                if engine == ENGINE_LIGHT:
                    self.load_light()
                else:
                    self._with_cpu_fallback(
                        self.load_classic if engine == ENGINE_CLASSIC else self._load_expressive)
            return self.device

    def _unload(self, engine: str) -> None:
        """Retire un moteur de la mémoire ; il sera rechargé si une voix en a besoin."""
        if engine == ENGINE_LIGHT:
            self._light.close()
            self._light = None
        elif engine == ENGINE_CLASSIC:
            self._classic = None
            self._classic_latents.clear()
        else:
            self._model = None
        gc.collect()
        if "torch" in sys.modules:
            accel.release_memory(sys.modules["torch"], self.device)

    def _free_memory(self) -> float | None:
        import torch

        return accel.free_memory(torch, self.device)

    def _make_room(self, engine: str) -> bool:
        """Libère la carte graphique avant d'y charger `engine`. Retourne False s'il n'y tient pas.

        Les gros moteurs se remplacent l'un l'autre, et n'arrêtent le léger (0,8 Go) que si ça ne
        suffit pas. Le léger, lui, ne retire qu'un moteur inutilisé depuis IDLE_SECONDS : un chat qui
        alterne les voix rechargerait sinon plusieurs Go à chaque message."""
        for other in (ENGINE_EXPRESSIVE, ENGINE_CLASSIC, ENGINE_LIGHT, None):
            free = self._free_memory()
            if free is None or free >= VRAM_NEEDED[engine]:
                return True
            if other in (None, engine) or not self.is_loaded(other):
                continue
            if other == ENGINE_LIGHT and self._light.cpu:
                continue  # il n'occupe pas la carte
            if engine == ENGINE_LIGHT and time.monotonic() - self._last_used.get(other, float("-inf")) < IDLE_SECONDS:
                continue
            log.info("Mémoire graphique juste (%.1f Go libres) : moteur %s déchargé.", free, other)
            self._unload(other)
        return False

    def release_unused(self, engines_in_use) -> None:
        """Décharge les moteurs qui ne servent plus à aucune voix. engines_in_use() donne ceux qui
        servent : appelé une fois le moteur libre, au cas où une voix aurait changé entre-temps."""
        with self._lock:
            used = engines_in_use()
            for engine in (ENGINE_EXPRESSIVE, ENGINE_CLASSIC, ENGINE_LIGHT):
                if engine not in used and self.is_loaded(engine):
                    log.info("Plus aucune voix n'utilise le moteur %s : il est déchargé.", engine)
                    self._unload(engine)

    def _load_expressive(self):
        if self._model is not None:
            return self._model
        self._prepare_device()
        self._make_room(ENGINE_EXPRESSIVE)
        import torch

        from .expressive import ExpressiveModel

        model_dir = ensure_model_downloaded()
        device = self.device
        if device not in EXPRESSIVE_DEVICES:  # le moteur classique, lui, reste sur le GPU
            log.warning("Le moteur expressif ne sait pas utiliser %s : il tourne sur le processeur.",
                        self.device_label)
            device = "cpu"
        log.info("Chargement du moteur expressif sur %s...", accel.describe(torch, device))
        self._model = ExpressiveModel(model_dir, device)  # si la carte refuse : voir _with_cpu_fallback
        log.info("Moteur expressif chargé.")
        self._last_used[ENGINE_EXPRESSIVE] = time.monotonic()
        remove_old_model()
        return self._model

    # ------------------------------------------------------------------ voix
    @staticmethod
    def _load_samples(paths: list[str]) -> list[np.ndarray]:
        from .audio_io import load_mono

        return [load_mono(p, SR) for p in paths]

    def _get_cond(self, voice: Voice):
        import torch

        from .expressive import VoiceCond

        key = str(voice.folder)
        cached = self._voices.get(key)
        if cached is not None and cached[1] == voice.samples:
            return cached[0]
        path = voice.cond_path
        if path.exists():
            try:
                # weights_only : un dossier de voix reçu d'ailleurs ne peut pas exécuter de code.
                data = torch.load(path, map_location="cpu", weights_only=True)
                if data.get("version") == CACHE_VERSION and data.get("samples") == voice.samples:
                    cond = VoiceCond.from_state(data["state"])
                    self._voices[key] = (cond, list(voice.samples))
                    return cond
            except Exception as exc:  # cache corrompu : on recalcule
                log.warning("Cache de voix ignoré (%s)", exc)
        log.info("Analyse de la voix « %s » (timbre et intonations)...", voice.name)
        cond = self._model.analyze_voice(self._load_samples(voice.sample_paths))
        torch.save({"version": CACHE_VERSION, "samples": list(voice.samples), "state": cond.state()}, path)
        self._voices[key] = (cond, list(voice.samples))
        return cond

    def _emotion_cond(self, voice: Voice, cond, keys):
        """Référence de la voix pour cette émotion : l'extrait fourni par le streamer où la
        voix la joue elle-même, sinon la référence habituelle."""
        for style in styles_mod.get_styles(keys):
            if not style.emotion:
                continue
            own = voice.style_samples(style.key)
            if not own:
                continue
            key = f"{voice.folder}#{style.key}"
            cached = self._guides.get(key)
            if cached is None or cached[1] != own:
                emotion = np.concatenate(self._load_samples(own))
                cached = (self._model.emotion_voice(emotion, self._load_samples(voice.sample_paths)), own)
                self._guides[key] = cached
            return cached[0]
        return cond

    # ------------------------------------------------------------------ moteur léger
    def load_light(self):
        """Démarre Qwen3-TTS (télécharge ~870 Mo la première fois) pour les voix « léger »."""
        with self._lock:
            if self._light is not None and self._light.cpu and self.requested_device != "cpu":
                if self._light.retry.ready():  # carte pleine ou en panne tout à l'heure
                    if self._make_room(ENGINE_LIGHT):
                        self._light.try_card()
                    else:
                        self._light.retry.postpone()
            if self._light is None:
                self._prepare_device()
                server, model_dir = light.ensure_runtime_downloaded(), light.ensure_model_downloaded()
                log.info("Chargement du moteur léger...")
                cpu = self.requested_device == "cpu"
                if not cpu and not self._make_room(ENGINE_LIGHT):
                    log.warning("Carte graphique pleine : le moteur léger démarre sur le processeur.")
                    cpu = True
                self._light = light.LightModel(server, model_dir, cpu=cpu)
                if cpu:
                    self._light.retry.postpone()
                log.info("Moteur léger chargé (%s).", "processeur" if self._light.cpu else "carte graphique")
            return self._light

    def _light_ref(self, voice: Voice, keys=()) -> bytes:
        """Extrait que le modèle imite : celui de l'émotion demandée si la voix en a un, sinon la voix."""
        key, paths = str(voice.folder), voice.sample_paths
        for style in styles_mod.get_styles(keys):
            own = voice.style_samples(style.key) if style.emotion else []
            if own:
                key, paths = f"{voice.folder}#{style.key}", own
                break
        cached = self._light_refs.get(key)
        if cached is None or cached[1] != paths:
            cached = (light.reference(self._load_samples(paths), calm=key == str(voice.folder)), list(paths))
            self._light_refs[key] = cached
        return cached[0]

    # ------------------------------------------------------------------ moteur classique
    def load_classic(self):
        """Charge XTTS-v2 (télécharge ~1,8 Go la première fois) pour les voix « classique »."""
        with self._lock:
            if self._classic is not None:
                return self._classic
            self._prepare_device()
            self._make_room(ENGINE_CLASSIC)
            from . import classic

            model_dir = classic.ensure_model_downloaded()
            log.info("Chargement du moteur classique sur %s...", self.device_label)
            self._classic = classic.ClassicModel(model_dir, self.device)  # voir _with_cpu_fallback
            log.info("Moteur classique chargé.")
            self._last_used[ENGINE_CLASSIC] = time.monotonic()
            return self._classic

    def _classic_latent(self, key: str, paths: list[str], cache: Path | None):
        """(latent de ton, empreinte de timbre) d'extraits, en mémoire et sur disque."""
        import torch

        names = [Path(p).name for p in paths]
        cached = self._classic_latents.get(key)
        if cached is not None and cached[1] == names:
            return cached[0]
        lat = None
        if cache is not None and cache.exists():
            try:
                # weights_only : voir _get_cond
                data = torch.load(cache, map_location="cpu", weights_only=True)
                if (data.get("samples") == names and "spk" in data
                        and data.get("seconds") == COND_SECONDS):  # sinon : calculé sur 30 s avant la 0.3.1
                    lat = (data["gpt"].to(self.device), data["spk"].to(self.device))
            except Exception as exc:
                log.warning("Cache de voix ignoré (%s)", exc)
        if lat is None:
            gpt, spk = self._classic.latents(paths)
            lat = (gpt, spk)
            if cache is not None:
                torch.save({"samples": names, "seconds": COND_SECONDS, "gpt": gpt.cpu(), "spk": spk.cpu()}, cache)
        self._classic_latents[key] = (lat, names)
        return lat

    def _classic_voice(self, voice: Voice):
        self.load_classic()
        log.info("Voix « %s » : moteur classique.", voice.name)
        return self._classic_latent(str(voice.folder), voice.sample_paths, voice.latents_path)

    def _classic_emotion(self, voice: Voice, keys, gpt, pitch_hint: float):
        """Latent de ton pour la première émotion demandée.

        Extrait fourni pour la voix : son latent remplace celui de la voix. Sinon, on ajoute
        au latent de la voix l'écart entre un acteur qui joue l'émotion et le même acteur
        neutre : le ton change, le timbre reste celui de la voix."""
        for style in styles_mod.get_styles(keys):
            if not style.emotion:
                continue
            own = voice.style_samples(style.key)
            if own:
                return self._classic_latent(f"{voice.folder}#{style.key}", own,
                                            voice.style_dir(style.key) / "latents.pt")[0]
            gender = "m" if 0 < pitch_hint < 165 else "f"
            prompt = style.prompt or style.key
            asset = bundled_emotion_file(prompt, gender)
            neutral = bundled_emotion_file(prompt, asset.stem[-1], "neutral") if asset else None
            if asset is None or neutral is None:
                return gpt
            emo = self._classic_latent(f"asset#{asset.name}", [str(asset)], None)[0]
            neu = self._classic_latent(f"asset#neutral/{neutral.name}", [str(neutral)], None)[0]
            return gpt + style.classic_strength * (emo - neu)
        return gpt

    def _classic_pitch(self, voice: Voice) -> float:
        """Hauteur moyenne de la voix (choisit un acteur homme ou femme pour les émotions)."""
        key = str(voice.folder)
        cached = self._pitches.get(key)
        if cached is None or cached[1] != voice.samples:
            from .expressive import median_pitch

            try:
                pitch = float(median_pitch(np.concatenate(self._load_samples(voice.sample_paths[:3]))[: SR * 30], SR))
            except Exception:
                pitch = 0.0
            cached = (pitch, list(voice.samples))
            self._pitches[key] = cached
        return cached[0]

    def _set_device(self, device: str) -> None:
        self.device = device
        self.device_label = accel.describe(sys.modules.get("torch"), device)
        if self.on_device_change:
            self.on_device_change(self.device_label)

    def _fall_back_to_cpu(self) -> None:
        def move(thing):
            try:
                return thing.to("cpu")
            except Exception as exc:  # pilote redémarré : ce qui était sur la carte est perdu
                log.warning("Modèle perdu avec la carte (%s) : il sera relu sur le disque.", exc)
                return None

        self._card = self.device
        if self._model is not None:
            self._model = move(self._model)
        if self._classic is not None:
            self._classic = move(self._classic)
        self._classic_latents.clear()  # relus sur le disque, à côté des extraits
        self._set_device("cpu")

    def _back_to_card(self, voice: Voice) -> None:
        """Après une panne, réessaie la carte de temps en temps : un jeu fermé ou un pilote
        remis d'aplomb ne doivent pas laisser la synthèse lente jusqu'à la relance de l'appli."""
        engine = self._engine_of(voice)
        if self._card is None or engine == ENGINE_LIGHT or not self._card_retry.ready():
            return
        free = accel.free_memory(sys.modules.get("torch"), self._card)
        if free is not None and free < VRAM_NEEDED[engine]:
            self._card_retry.postpone()
            return
        log.info("Nouvel essai de la carte graphique.")
        for loaded in (ENGINE_EXPRESSIVE, ENGINE_CLASSIC):
            if self.is_loaded(loaded):
                self._unload(loaded)  # rechargé sur la carte quand une voix en a besoin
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

    def _with_cpu_fallback(self, fn):
        try:
            result = fn()
            self._odd_errors = 0
            if self.device != "cpu":
                self._card_retry.worked()
            return result
        except (Cancelled, light.LightError):
            raise  # le léger a déjà essayé le processeur ; les autres moteurs restent sur la carte
        except Exception as exc:
            if self.device == "cpu" or not self._is_card_failure(exc):
                raise
            log.warning("Échec sur %s (%s: %s) : passage sur le processeur.",
                        self.device_label, type(exc).__name__, exc)
        # Hors du « except » : l'erreur ne retient plus ce qui occupait la carte.
        self._fall_back_to_cpu()
        return fn()

    def _engine_of(self, voice: Voice) -> str:
        return (ENGINE_LIGHT if voice.is_light else
                ENGINE_CLASSIC if self.uses_classic(voice) else ENGINE_EXPRESSIVE)

    def prepare_voice(self, voice: Voice) -> None:
        with self._lock:
            if voice.is_light:
                self.load_light()
                self._light_ref(voice)
                return
            self._back_to_card(voice)
            if self.uses_classic(voice):
                self._with_cpu_fallback(lambda: self._classic_voice(voice))
                return

            def prepare():
                self._load_expressive()
                self._get_cond(voice)

            self._with_cpu_fallback(prepare)

    def forget_voice(self, voice: Voice) -> None:
        prefix = str(voice.folder)
        self._voices.pop(prefix, None)
        self._classic_latents.pop(prefix, None)
        self._pitches.pop(prefix, None)
        self._light_refs.pop(prefix, None)
        for cache in (self._guides, self._classic_latents, self._light_refs):
            for key in [k for k in cache if k.startswith(prefix + "#")]:
                cache.pop(key, None)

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
        out = []
        for audio, keys in pieces:
            audio = time_stretch(audio, styles_mod.effective_speed(speed, keys))
            if keys:
                audio = styles_mod.apply_effects(audio, SAMPLE_RATE, keys)
            out.append(audio)
        if not out:
            return np.zeros(int(SAMPLE_RATE * PAUSE_SECONDS), dtype=np.float32)
        out.append(np.zeros(int(SAMPLE_RATE * END_SECONDS), dtype=np.float32))
        return np.concatenate(out).astype(np.float32)

    def _synthesize(
        self, segs, voice: Voice, temperature: float, get_voice=None, cancelled=None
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

        def sentences(text, *limit):
            for chunk in split_text(text, *limit):
                if cancelled and cancelled():
                    raise Cancelled
                yield chunk

        silence = np.zeros(int(SAMPLE_RATE * PAUSE_SECONDS), dtype=np.float32)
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
            text = styles_mod.apply_text(seg.value, keys)
            lang = seg.lang or v.language
            self._last_used[self._engine_of(v)] = time.monotonic()
            if v.is_light:
                model, ref = self.load_light(), self._light_ref(v, keys)
                for chunk in sentences(text):
                    parts.extend([upsample(model.speak(chunk, lang, ref)), silence])
                continue
            if self.uses_classic(v):
                gpt, spk = self._classic_voice(v)  # en cache après la première fois
                gpt = self._classic_emotion(v, keys, gpt, self._classic_pitch(v))
                temp = styles_mod.classic_temperature(temperature)
                for chunk in sentences(text, 220):
                    wav = self._classic.speak(chunk, lang, gpt, spk, temperature=temp)
                    parts.extend([upsample(np.asarray(wav, dtype=np.float32)), silence])
                continue
            self._load_expressive()
            cond = self._emotion_cond(v, self._get_cond(v), keys)  # en cache après la première fois
            instruction = styles_mod.instruction(keys, model_language(lang))
            for chunk in sentences(text):
                wav = self._model.generate(chunk, cond, instruction)
                parts.extend([np.asarray(wav, dtype=np.float32), silence])
        return [(np.concatenate(p), k) for p, k in groups if p]
