"""Moteur « Expressif » : VoxCPM2 (OpenBMB, licence Apache 2.0).

Le timbre et la façon de parler viennent d'un passage de 60 s des extraits de la voix (le
passage le plus parlé et le plus vivant ; tout, s'il y a moins de 60 s). L'émotion est demandée au modèle par une courte
consigne écrite devant le texte, « (en colère, crie) Tu as perdu ! » : c'est lui qui la joue,
avec le timbre de la voix. Aucun traitement du son n'est appliqué aux émotions.

Le modèle lit tout ce qui est entre parenthèses au début du texte comme une consigne : les
parenthèses tapées dans le chat sont donc retirées (voir clean_text), elles sont lues.
"""

from __future__ import annotations

import gc
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import accel
from .download import File

log = logging.getLogger(__name__)

SR = 24000          # extraits des voix
OUTPUT_SR = 48000   # son produit par le modèle
REF_SECONDS = 60    # passage de référence (essayé sur 5 voix : aussi fidèle et aussi bien dit que 25 s)
ENCODE_SECONDS = 20  # encodé par morceaux : 60 s d'un coup demandent 11 Go de mémoire
MIN_REF_SECONDS = 8  # extrait d'émotion plus court : complété par la voix normale
CFG = 2.0           # réglages par défaut du modèle
STEPS = 10
STEP_SECONDS = 0.16  # son produit par pas de génération
# Sur une carte graphique (voir _to_card) :
LM_BITS = 4          # poids du modèle de langage
SOUND_BITS = 8       # poids de la partie qui produit le son, plus sensible
MEMORY_STEPS = 256   # la mémoire de travail du modèle grandit par paliers (pas de 0,16 s ou jetons)
ENCODER_STEPS = 64   # pas de l'extrait de référence lus d'un coup
SLOW_LINK = 8        # Go/s entre le PC et la carte : en dessous, le modèle de langage loge sur la carte
ROOM_ON_CARD = 2.5   # Go libres qu'il faut pour cela
TAIL_STEPS = 3       # pas générés après le signal de fin du modèle, qui arrive souvent trop tôt
MIN_STEPS = 3        # le modèle ignore lui-même un signal de fin dans ses tout premiers pas

REPO_ID = "openbmb/VoxCPM2"
REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"  # version figée
MODEL_FILES = (
    File("config.json", 4336, "405f0dcd92f7feba6011ed4eac5c8d4f74cba9712f07fd5cfa3063bbdd95402c"),
    File("tokenizer.json", 3676772, "f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20"),
    File("tokenizer_config.json", 5059, "e78a3ebb48a0b9437efd1823b6b726c823da89e49dd8bcc90c02419d9baa772b"),
    File("special_tokens_map.json", 1632, "068594063e37662c02b21acf42ebb334ef6a74fb810e68a2368f88f08351de76"),
    File("tokenization_voxcpm2.py", 2895, "84489ea32b6ee0cae22ed5480cacb6df85c46624c3119be9a2021c3649a12729"),
    File("audiovae.pth", 376951122, "94b5d51e107e0507d4acc976cfdadb64edd6fd06d1f751dadbf2fd1594274bf1"),
    File("model.safetensors", 4580080592, "f7f964cfa9da23653baec6e6f7750719977ad944ed9f95fe52fe3a620506891d"),
)
REQUIRED_FILES = ("config.json", "model.safetensors", "audiovae.pth", "tokenizer.json", "tokenizer_config.json")
DEVICES = ("cuda", "mps", "cpu")  # « cuda » couvre NVIDIA et AMD (ROCm) ; pas les GPU Intel

# Langues proposées par l'appli (toutes parlées par VoxCPM2), codes ISO 639-1.
LANGUAGES = (
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms",
    "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
)
# Anciens codes (XTTS) -> codes du modèle
LANGUAGE_FIXES = {"zh-cn": "zh"}


def model_language(code: str | None) -> str | None:
    """Code de langue connu, ou None. Le modèle reconnaît la langue à l'écrit : le code ne
    sert qu'à choisir la langue de la consigne d'émotion."""
    if not code:
        return None
    code = LANGUAGE_FIXES.get(code.lower(), code.lower())
    return code if code in LANGUAGES else None


def clean_text(text: str) -> str:
    """Texte à lire : sans parenthèses (consignes du modèle) ni accolades (phonèmes)."""
    text = re.sub(r"[(){}（）]", ",", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*,(?:\s*,)*", ",", text)           # virgules en double
    text = re.sub(r",\s*([.!?…])", r"\1", text)
    text = re.sub(r"([.!?…]),", r"\1", text)
    return re.sub(r",(?=[^\s\d])", ", ", text).strip(" ,")


# --------------------------------------------------------------------------- analyse audio
def _frames_rms(audio: np.ndarray, sr: int, hop_s: float = 0.02) -> np.ndarray:
    hop = max(1, int(sr * hop_s))
    n = audio.size // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[: n * hop].reshape(n, hop).astype(np.float64)
    return np.sqrt((frames ** 2).mean(axis=1)).astype(np.float32)


def pitch_track(audio: np.ndarray, sr: int) -> np.ndarray:
    """Hauteur (Hz) des trames voisées, rapide (YIN), pour comparer des voix entre elles."""
    import librosa

    if audio.size < sr // 2:
        return np.zeros(0, dtype=np.float32)
    f0 = librosa.yin(audio.astype(np.float32), fmin=60, fmax=600, sr=sr, frame_length=1024,
                     hop_length=320)
    rms = _frames_rms(audio, sr, 320 / sr)[: f0.size]
    f0 = f0[: rms.size]
    voiced = rms > max(1e-4, 0.25 * float(np.median(rms[rms > 0])) if np.any(rms > 0) else 1e-4)
    f0 = f0[voiced]
    return f0[(f0 > 65) & (f0 < 590)].astype(np.float32)


def median_pitch(audio: np.ndarray, sr: int) -> float:
    f0 = pitch_track(audio, sr)
    return float(np.median(f0)) if f0.size else 0.0


def window_scores(audio: np.ndarray, sr: int, seconds: float, hop: float = 1.0):
    """(début, parole, expressivité) de chaque fenêtre de `seconds` secondes.

    parole : part du temps où quelqu'un parle (0..1) ; expressivité : variation de la
    hauteur (demi-tons) et du volume, ce qui fait la différence entre une lecture plate
    et la vraie façon de parler de la personne.
    """
    win, step = int(sr * seconds), max(1, int(sr * hop))
    out = []
    if audio.size <= win:
        starts = [0]
    else:
        starts = list(range(0, audio.size - win + 1, step))
    rms_all = _frames_rms(audio, sr)
    gate = 0.1 * float(np.percentile(rms_all, 95)) if rms_all.size else 0.0
    for s in starts:
        chunk = audio[s: s + win]
        rms = _frames_rms(chunk, sr)
        speech = float(np.mean(rms > gate)) if rms.size else 0.0
        f0 = pitch_track(chunk, sr)
        if f0.size > 10:
            semis = 12 * np.log2(f0 / np.median(f0))
            pitch_var = float(np.std(semis))
        else:
            pitch_var = 0.0
        loud = rms[rms > gate]
        dyn = float(np.std(20 * np.log10(loud + 1e-6))) if loud.size > 10 else 0.0
        out.append((s, speech, pitch_var + 0.15 * dyn))
    return out


def pick_windows(audio: np.ndarray, sr: int, seconds: float, count: int) -> list[int]:
    """Débuts des meilleures fenêtres (beaucoup de parole, intonation vivante), sans
    chevauchement. Une fenêtre presque muette ou bruitée n'est jamais choisie."""
    scored = window_scores(audio, sr, seconds)
    good = [w for w in scored if w[1] >= 0.55] or sorted(scored, key=lambda w: -w[1])[:1]
    good.sort(key=lambda w: -(w[2] + 2.0 * w[1]))
    win = int(sr * seconds)
    chosen: list[int] = []
    for s, _, _ in good:
        if all(abs(s - c) >= win for c in chosen):
            chosen.append(s)
        if len(chosen) >= count:
            break
    return chosen


def trim_tail(audio: np.ndarray, sr: int, start: int) -> np.ndarray:
    """Fin de la phrase : on garde la voix jusqu'à son premier vrai silence après `start`.

    `start` est l'endroit où le modèle voulait s'arrêter, parfois au milieu de la dernière
    syllabe. 100 ms de calme : plus long que le silence d'un « t » ou d'un « p » dans un mot.
    """
    if not 0 < start < audio.size:
        return audio
    hop = max(1, int(sr * 0.01))
    rms = _frames_rms(audio, sr, 0.01)
    speech = float(np.percentile(rms, 90)) if rms.size else 0.0
    quiet = rms < 0.03 * speech
    first = max(0, start // hop - 10)  # le silence a pu commencer juste avant le signal de fin
    end = audio.size
    for i in range(first, quiet.size - 9):
        if quiet[i: i + 10].all():
            end = min(audio.size, (i + 10) * hop)
            break
    out = audio[:end].copy()
    fade = min(int(sr * 0.02), out.size)  # pas de « clic », même si la voix ne s'est pas tue
    out[out.size - fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


class LateStop:
    """Retarde de TAIL_STEPS pas le signal de fin de VoxCPM2 (branché sur sa « stop_head »).

    Sans cela, la dernière syllabe est régulièrement coupée."""

    def __init__(self, steps: int = TAIL_STEPS):
        self.steps = steps
        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.left: int | None = None  # pas encore à générer ; None : pas de signal de fin
        self.late = False             # la génération s'est terminée avec du rab

    def __call__(self, _module, _inputs, logits):
        self.step += 1
        if self.left is None:
            if self.step <= MIN_STEPS or int(logits.argmax(dim=-1)[0]) != 1:
                return None  # signal du modèle inchangé
            self.left = self.steps
        stop = self.left == 0
        self.late = stop
        self.left -= 1
        forced = logits.clone()
        forced[..., 0], forced[..., 1] = (0.0, 1.0) if stop else (1.0, 0.0)
        return forced


# --------------------------------------------------------------------------- voix
@dataclass
class VoiceCond:
    """Ce que le modèle retient d'une voix (mis en cache dans config/voices/<voix>/voix.pt)."""
    ref: object  # passage de référence encodé, gardé sur le processeur

    def state(self) -> dict:
        return {"ref": self.ref.cpu()}

    @classmethod
    def from_state(cls, data: dict) -> "VoiceCond":
        return cls(data["ref"])


# --------------------------------------------------------------------------- modèle
def _growing_memory(lm):
    """Mémoire de travail d'un modèle de langage, à la taille de la phrase. Celle du modèle est
    prévue pour 8192 pas (20 minutes de son) et occupe 0,3 Go en permanence."""
    import torch

    class Memory:
        kv_cache, current_length = None, 0

        def _grow(self, like=None):
            old = self.kv_cache
            size = (self.current_length // MEMORY_STEPS + 1) * MEMORY_STEPS
            shape = (2, len(lm.layers), like.shape[0], like.shape[1], size, like.shape[3])
            self.kv_cache = torch.zeros(shape, dtype=like.dtype, device=like.device)
            return old

        def fill_caches(self, kv_caches):
            self.clear()
            self.current_length = kv_caches[0][0].size(2)
            self._grow(kv_caches[0][0])
            for i, (keys, values) in enumerate(kv_caches):
                self.kv_cache[0, i, :, :, : self.current_length] = keys
                self.kv_cache[1, i, :, :, : self.current_length] = values

        def step(self) -> int:
            if self.current_length >= self.kv_cache.shape[4]:
                old = self._grow(self.kv_cache[0, 0])
                self.kv_cache[:, :, :, :, : old.shape[4]] = old
            self.current_length += 1
            return self.current_length - 1

        def get_layer_cache(self, i):
            return self.kv_cache[0, i], self.kv_cache[1, i]

        def clear(self):
            self.kv_cache, self.current_length = None, 0

    return Memory()


def _recorded(solve):
    """La diffusion refait exactement la même suite de calculs à chaque pas. On l'enregistre la
    première fois (CUDA Graph), puis la carte la rejoue seule : même résultat, trois fois plus vite."""
    import torch

    graph = inputs = output = None

    def replay(x, t_span, mu, cond, **settings):
        nonlocal graph, inputs, output
        given = (x, t_span, mu, cond)
        if graph is False:
            return solve(*given, **settings)
        if graph is None:
            first = solve(*given, **settings)  # à blanc : la préparation du premier appel ne s'enregistre pas
            inputs = tuple(tensor.clone() for tensor in given)
            recording = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(recording):
                    output = solve(*inputs, **settings)
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                log.warning("Enregistrement de la diffusion impossible (%s) : calcul pas à pas, plus lent.", exc)
                graph = False
                return first
            graph = recording
        for mine, new in zip(inputs, given):
            mine.copy_(new)
        graph.replay()
        return output.clone()

    return replay


class ExpressiveModel:
    """VoxCPM2 chargé directement (sans débruiteur ni normaliseur de texte)."""

    def __init__(self, model_dir: Path, device: str):
        self.model_dir = Path(model_dir)
        self._load(device)

    def _load(self, device: str) -> None:
        from voxcpm.model import voxcpm2

        voxcpm2.tqdm = lambda it, *args, **kwargs: it  # pas de barre de progression à chaque phrase
        # optimize=False : torch.compile demande un compilateur C++ sous Windows.
        # Sur Mac, la mémoire est partagée avec le processeur et le modèle y est capricieux : tel quel.
        compact = device not in ("cpu", "mps")
        self.tts = voxcpm2.VoxCPM2Model.from_local(str(self.model_dir), optimize=False,
                                                   device="cpu" if compact else device)
        self.device = device
        if compact:
            self._to_card(device)
        self._late_stop = LateStop()
        self.tts.stop_head.register_forward_hook(self._late_stop)
        inference = self.tts._inference

        def restart(*args, **kwargs):  # appelé à chaque essai : le modèle recommence s'il a raté
            self._late_stop.reset()
            return inference(*args, **kwargs)

        self.tts._inference = restart

    def _to_card(self, device: str) -> None:
        """Sur la carte : ce qui sert à chaque phrase, compressé. L'analyse d'une voix et le
        dictionnaire des mots restent sur le processeur."""
        import torch

        from .compact import compress, keep_in_ram, link_speed

        tts = self.tts
        dtype = tts._dtype()
        speed, free = link_speed(device, SLOW_LINK), accel.free_memory(torch, device)
        on_card = speed < SLOW_LINK and (free is None or free > ROOM_ON_CARD)
        log.info("Envoi vers la carte : %.0f Go/s ou plus ; modèle de langage %s.", speed,
                 "sur la carte" if on_card else "dans la mémoire du PC")
        for lm in (tts.base_lm, tts.residual_lm):
            lm.kv_cache = _growing_memory(lm)
            compress(lm, LM_BITS, dtype)
            if not on_card:
                keep_in_ram(lm)
        for part in (tts.feat_encoder, tts.feat_decoder):
            compress(part, SOUND_BITS, dtype)
        encode = tts.feat_encoder.forward
        # L'extrait de référence, par morceaux (chaque pas se calcule seul) : moins de mémoire d'un coup.
        tts.feat_encoder.forward = lambda x: torch.cat([encode(part) for part in x.split(ENCODER_STEPS, dim=1)], dim=1)
        words, vae = tts.base_lm.embed_tokens, tts.audio_vae
        tts.base_lm.embed_tokens = None

        class Words(torch.nn.Module):
            def forward(self, tokens):
                return words(tokens.cpu()).to(device)

        for name, part in tts.named_children():
            if part is not vae:
                part.to(device)
        tts.base_lm.embed_tokens = Words()
        if torch.version.cuda:  # NVIDIA ; pas essayé sur AMD
            tts.feat_decoder.solve_euler = _recorded(tts.feat_decoder.solve_euler)
        for module in vae.decoder.modules():
            if hasattr(module, "weight_g"):
                torch.nn.utils.remove_weight_norm(module)
        plain = vae.decode

        def decode(latents, *args, **kwargs):
            for lm in (tts.base_lm, tts.residual_lm):
                lm.kv_cache.clear()
            accel.release_memory(torch, device)
            with accel.few_threads(torch):
                return plain(latents.cpu(), *args, **kwargs)

        vae.decode = decode
        tts.device = device

    def to(self, device: str) -> "ExpressiveModel":
        """Le modèle se règle (précision, mémoire) à la création : on le recharge."""
        if device != self.device:
            self.tts = None
            gc.collect()  # rend la mémoire de la carte avant de relire
            self._load(device)
        return self

    def _encode(self, audio24: np.ndarray):
        import librosa
        import torch

        tts = self.tts
        a16 = librosa.resample(audio24.astype(np.float32), orig_sr=SR, target_sr=tts._encode_sample_rate)
        audio = torch.from_numpy(a16).unsqueeze(0)
        patch = tts.patch_size * tts.chunk_size
        if audio.size(1) % patch:
            audio = torch.nn.functional.pad(audio, (0, patch - audio.size(1) % patch))
        place = next(tts.audio_vae.encoder.parameters()).device
        step = max(1, ENCODE_SECONDS * tts._encode_sample_rate // patch) * patch
        with torch.inference_mode(), accel.few_threads(torch):
            feat = torch.cat([tts.audio_vae.encode(part.to(place), tts._encode_sample_rate).cpu()
                              for part in audio.split(step, dim=1)], dim=-1)
        accel.release_memory(torch, tts.device)
        return feat.view(tts.audio_vae.latent_dim, -1, tts.patch_size).permute(1, 2, 0).clone()

    def analyze_voice(self, samples24: list[np.ndarray]) -> VoiceCond:
        """Cherche dans TOUS les extraits les 60 s où la personne parle le plus et avec le
        plus d'intonation."""
        samples24 = [s.astype(np.float32) for s in samples24 if s.size]
        if not samples24:
            raise ValueError("aucun extrait")
        whole = np.concatenate(samples24)
        start = pick_windows(whole, SR, REF_SECONDS, 1)[0]
        return VoiceCond(self._encode(whole[start: start + REF_SECONDS * SR]))

    def emotion_voice(self, emotion24: np.ndarray, samples24: list[np.ndarray]) -> VoiceCond:
        """Référence tirée d'un extrait où la voix joue elle-même l'émotion."""
        audio = emotion24[: REF_SECONDS * SR].astype(np.float32)
        missing = MIN_REF_SECONDS * SR - audio.size
        if missing > 0 and samples24:
            whole = np.concatenate(samples24)
            start = pick_windows(whole, SR, MIN_REF_SECONDS, 1)[0]
            audio = np.concatenate([audio, whole[start: start + missing]])
        return VoiceCond(self._encode(audio))

    def generate(self, text: str, voice: VoiceCond, instruction: str = "") -> np.ndarray:
        """Une phrase (ou un petit paragraphe) -> signal float32 à 48 kHz."""
        text = clean_text(text)
        if not text:
            return np.zeros(0, dtype=np.float32)
        if instruction:
            text = f"({instruction}){text}"
        # Le modèle juge « raté » un son trop long pour le texte et recommence : sa limite
        # (6 pas de 0,16 s par jeton) est trop courte pour un message d'un mot comme « lol ».
        ratio = max(6.0, 20 / max(1, len(self.tts.text_tokenizer(text))))
        wav, _, _ = self.tts.generate_with_prompt_cache(
            target_text=text, prompt_cache={"ref_audio_feat": voice.ref, "mode": "reference"},
            cfg_value=CFG, inference_timesteps=STEPS, retry_badcase=True,
            retry_badcase_ratio_threshold=ratio,
        )
        audio = wav.squeeze(0).float().cpu().numpy().astype(np.float32)
        late = getattr(self, "_late_stop", None)
        if late is not None and late.late:
            audio = trim_tail(audio, OUTPUT_SR, audio.size - int(late.steps * STEP_SECONDS * OUTPUT_SR))
        return audio
