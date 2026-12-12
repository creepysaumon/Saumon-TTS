"""Cœur du moteur de voix : Chatterbox Multilingual V3 (Resemble AI, licence MIT).

Pourquoi ce modèle : il sépare deux choses que XTTS mélangeait.
  * le TIMBRE (à qui appartient la voix) vient des extraits de la voix clonée ;
  * le JEU (intonation, rythme, énergie, émotion) vient d'un « extrait-guide » de 6 s que
    le modèle prolonge, plus un réglage d'intensité (« exagération »).

Pour une voix normale, l'extrait-guide est pris dans les extraits de la voix elle-même :
le modèle reprend alors ses intonations, pas seulement son timbre. Pour une émotion,
l'extrait-guide est quelqu'un qui joue vraiment cette émotion (un extrait d'émotion fourni
par le streamer pour cette voix, sinon un extrait d'acteur fourni avec l'application),
et c'est le modèle lui-même qui parle en colère, triste... avec le timbre de la voix.

Aucun traitement du son n'est appliqué aux émotions.
"""

from __future__ import annotations

import logging
import random
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SR = 24000          # sortie et référence du décodeur (S3Gen)
TOKEN_SR = 16000    # entrée du tokeniseur de parole et de l'encodeur de voix
PROMPT_SECONDS = 6  # longueur de l'extrait-guide lu par le modèle (150 jetons)
REF_SECONDS = 10    # longueur de la référence de timbre du décodeur

REPO_ID = "ResembleAI/chatterbox"
T3_FILE = "t3_mtl23ls_v3.safetensors"
MODEL_FILES = (
    "ve.pt", T3_FILE, "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "Cangjie5_TC.json",
)
REQUIRED_FILES = MODEL_FILES[:4]

# Langues de Chatterbox Multilingual (codes ISO 639-1).
LANGUAGES = (
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms",
    "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
)
# Anciens codes (XTTS) -> codes du modèle
LANGUAGE_FIXES = {"zh-cn": "zh"}


def model_language(code: str | None) -> str | None:
    """Code de langue compris par le modèle, ou None (le modèle devine alors à l'écrit)."""
    if not code:
        return None
    code = LANGUAGE_FIXES.get(code.lower(), code.lower())
    return code if code in LANGUAGES else None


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


# --------------------------------------------------------------------------- conditions
@dataclass
class VoiceCond:
    """Tout ce que le modèle retient d'une voix (mis en cache dans config/voices/<voix>/)."""
    speaker: object                     # empreinte de la voix (encodeur de voix), (1, 256)
    gen: dict                           # référence de timbre du décodeur
    prompts: list = field(default_factory=list)  # extraits-guides (jetons), du meilleur au moins bon
    pitch: float = 0.0                  # hauteur médiane (Hz) : choix des extraits d'acteur

    def to(self, device):
        import torch

        self.speaker = self.speaker.to(device)
        self.gen = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.gen.items()}
        self.prompts = [p.to(device) for p in self.prompts]
        return self

    def state(self) -> dict:
        import torch

        return {
            "speaker": self.speaker.cpu(),
            "gen": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in self.gen.items()},
            "prompts": [p.cpu() for p in self.prompts],
            "pitch": self.pitch,
        }

    @classmethod
    def from_state(cls, data: dict) -> "VoiceCond":
        return cls(data["speaker"], dict(data["gen"]), list(data["prompts"]), float(data["pitch"]))


# Chatterbox 0.1.7 arrête la phrase dès que deux jetons identiques se suivent (protection
# contre les répétitions trop sévère : phrases coupées). On ne l'arrête qu'après une
# vraie répétition : 50 jetons identiques (2 s), ou 10 une fois le texte entièrement lu.
MAX_TOKEN_RUN, MAX_TOKEN_RUN_END = 50, 10


def _patch_early_stop() -> None:
    try:
        from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer
    except Exception:  # autre version : rien à corriger
        return
    if getattr(AlignmentStreamAnalyzer, "_saumon_patched", False):
        return
    original = AlignmentStreamAnalyzer.step

    def step(self, logits, next_token=None):
        last, run = getattr(self, "_run", (None, 0))
        run = run + 1 if next_token == last else 1
        self._run = (next_token, run)
        if run < (MAX_TOKEN_RUN_END if getattr(self, "complete", False) else MAX_TOKEN_RUN):
            return original(self, logits, None)
        self.generated_tokens = [next_token] * 3
        return original(self, logits, next_token)

    AlignmentStreamAnalyzer.step = step
    AlignmentStreamAnalyzer._saumon_patched = True


def _drop_attention_spies(tfmr) -> None:
    """Chaque génération laisse des « espions » d'attention accrochés au modèle : on les
    retire, sinon l'appli ralentit et la mémoire grossit message après message."""
    for layer in getattr(tfmr, "layers", []):
        hooks = layer.self_attn._forward_hooks
        for key in [k for k, h in hooks.items()
                    if "_add_attention_spy" in getattr(h, "__qualname__", "")]:
            del hooks[key]


def _make_watermark_optional() -> None:
    """Le paquet perth (filigrane inaudible) est facultatif : on s'en passe s'il manque."""
    try:
        import perth  # noqa: F401
    except Exception:
        sys.modules["perth"] = types.SimpleNamespace(PerthImplicitWatermarker=None)


class ExpressiveModel:
    """Chargement et génération. Pas de verrou ici : TTSEngine s'en charge."""

    def __init__(self, ckpt_dir: Path, device: str):
        import torch
        from safetensors.torch import load_file

        _make_watermark_optional()
        _patch_early_stop()
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.models.t3 import T3
        from chatterbox.models.t3.modules.t3_config import T3Config
        from chatterbox.models.tokenizers import MTLTokenizer
        from chatterbox.models.voice_encoder import VoiceEncoder

        ckpt_dir = Path(ckpt_dir)
        cpu = torch.device("cpu")
        self.ve = VoiceEncoder()
        self.ve.load_state_dict(torch.load(ckpt_dir / "ve.pt", map_location=cpu, weights_only=True))
        self.t3 = T3(T3Config.multilingual())
        state = load_file(str(ckpt_dir / T3_FILE))
        if "model" in state:
            state = state["model"][0]
        self.t3.load_state_dict(state)
        self.s3gen = S3Gen()
        self.s3gen.load_state_dict(
            torch.load(ckpt_dir / "s3gen.pt", map_location=cpu, weights_only=True)
        )
        self.tokenizer = MTLTokenizer(str(ckpt_dir / "grapheme_mtl_merged_expanded_v1.json"))
        for m in (self.ve, self.t3, self.s3gen):
            m.eval()
        self.device = "cpu"
        self.to(device)
        self._watermarker = None
        try:
            import perth

            if perth.PerthImplicitWatermarker is not None:
                self._watermarker = perth.PerthImplicitWatermarker()
        except Exception as exc:  # filigrane facultatif
            log.info("Filigrane audio indisponible (%s)", exc)

    def to(self, device: str) -> "ExpressiveModel":
        for m in (self.ve, self.t3, self.s3gen):
            m.to(device)
        self.device = device
        return self

    # ------------------------------------------------------------------ voix
    def prompt_tokens(self, audio24: np.ndarray):
        """Jetons de l'extrait-guide (6 premières secondes de audio24)."""
        import librosa
        import torch

        a16 = librosa.resample(audio24.astype(np.float32), orig_sr=SR, target_sr=TOKEN_SR)
        a16 = a16[: PROMPT_SECONDS * TOKEN_SR]
        plen = self.t3.hp.speech_cond_prompt_len
        with torch.inference_mode():
            tokens, _ = self.s3gen.tokenizer.forward([a16], max_len=plen)
        return torch.atleast_2d(tokens).to(self.device)

    def speaker_embedding(self, clips24: list[np.ndarray]):
        import librosa
        import torch

        clips16 = [librosa.resample(c.astype(np.float32), orig_sr=SR, target_sr=TOKEN_SR)
                   for c in clips24 if c.size > SR]
        with torch.inference_mode():
            emb = self.ve.embeds_from_wavs(clips16, sample_rate=TOKEN_SR)
        return torch.from_numpy(np.asarray(emb)).mean(dim=0, keepdim=True).float().to(self.device)

    def analyze_voice(self, samples24: list[np.ndarray], prompts: int = 4) -> VoiceCond:
        """Empreinte de toute la voix + meilleurs moments pour le timbre et l'intonation.

        Rien n'est coupé à l'aveugle : on cherche dans TOUS les extraits les passages où
        la personne parle le plus et avec le plus d'intonation.
        """
        import torch

        samples24 = [s.astype(np.float32) for s in samples24 if s.size]
        if not samples24:
            raise ValueError("aucun extrait")
        whole = np.concatenate(samples24)
        # Référence de timbre : les 10 s les plus parlées.
        ref_start = pick_windows(whole, SR, REF_SECONDS, 1)[0]
        ref = whole[ref_start: ref_start + REF_SECONDS * SR]
        with torch.inference_mode():
            gen = self.s3gen.embed_ref(ref, SR, device=self.device)
        # Extraits-guides : plusieurs passages différents, pour varier comme la vraie
        # personne d'un message à l'autre.
        starts = pick_windows(whole, SR, PROMPT_SECONDS, prompts)
        toks = [self.prompt_tokens(whole[s: s + PROMPT_SECONDS * SR]) for s in starts]
        # Empreinte : moyenne sur des morceaux de ~6 s de tous les extraits.
        pieces = [whole[i: i + 6 * SR] for i in range(0, max(1, whole.size - SR), 6 * SR)]
        speaker = self.speaker_embedding(pieces[:40])
        return VoiceCond(speaker, gen, toks, median_pitch(whole[: 60 * SR], SR))

    # ------------------------------------------------------------------ génération
    def generate(
        self, text: str, language: str | None, voice: VoiceCond, prompt=None,
        exaggeration: float = 0.5, cfg_weight: float = 0.5, temperature: float = 0.8,
        speaker=None, rng: random.Random | None = None,
    ) -> np.ndarray:
        """Une phrase (ou un petit paragraphe) -> signal float32 à 24 kHz.

        prompt : jetons de l'extrait-guide ; par défaut un des extraits de la voix.
        """
        import torch
        import torch.nn.functional as F
        from chatterbox.models.s3tokenizer import drop_invalid_tokens
        from chatterbox.models.t3.modules.cond_enc import T3Cond
        from chatterbox.mtl_tts import punc_norm

        if prompt is None and voice.prompts:
            prompt = (rng or random).choice(voice.prompts[:3])
        cond = T3Cond(
            speaker_emb=(speaker if speaker is not None else voice.speaker),
            cond_prompt_speech_tokens=prompt,
            emotion_adv=float(exaggeration) * torch.ones(1, 1, 1),
        ).to(device=self.device)
        tokens = self.tokenizer.text_to_tokens(punc_norm(text), language_id=model_language(language))
        tokens = tokens.to(self.device)
        tokens = torch.cat([tokens, tokens], dim=0)  # deux copies : guidage (CFG)
        hp = self.t3.hp
        tokens = F.pad(F.pad(tokens, (1, 0), value=hp.start_text_token), (0, 1), value=hp.stop_text_token)
        with torch.inference_mode():
            speech = self.t3.inference(
                t3_cond=cond, text_tokens=tokens, max_new_tokens=1000,
                temperature=temperature, cfg_weight=cfg_weight,
                repetition_penalty=1.2, min_p=0.05, top_p=1.0,
            )
            _drop_attention_spies(self.t3.tfmr)
            speech = drop_invalid_tokens(speech[0]).to(self.device)
            if speech.numel() == 0:
                return np.zeros(int(SR * 0.1), dtype=np.float32)
            wav, _ = self.s3gen.inference(speech_tokens=speech, ref_dict=voice.gen)
        wav = wav.squeeze(0).detach().float().cpu().numpy()
        # Le dernier jeton (juste avant la fin) donne ~40 ms de bruit : on le retire.
        keep = max(1, int(speech.shape[-1]) - 1) * (SR // 25)
        wav = wav[:keep]
        if self._watermarker is not None:
            try:
                wav = self._watermarker.apply_watermark(wav, sample_rate=SR)
            except Exception:
                pass
        return np.asarray(wav, dtype=np.float32)

    # ------------------------------------------------------------------ émotions
    def actor_cond(self, emotion24: np.ndarray, neutral24: np.ndarray):
        """Guide d'émotion : (jetons ému, empreinte ému, jetons neutre, empreinte neutre) de la
        même personne. À garder en cache."""
        return (self.prompt_tokens(emotion24), self.speaker_embedding([emotion24]),
                self.prompt_tokens(neutral24), self.speaker_embedding([neutral24]))

    def generate_guided(
        self, text: str, language: str | None, voice: VoiceCond, actor, variant: str = "V2",
        guidance: float = 3.0, exaggeration: float = 1.0, cfg_weight: float = 0.3,
        temperature: float = 0.8, rng=None,
    ) -> np.ndarray:
        """Génération avec « guidage d'émotion » : à chaque jeton, le modèle compare la même
        personne jouant l'émotion et parlant normalement, et amplifie l'écart. C'est ce qui
        rend l'émotion nette ; le timbre reste celui de la voix (décodeur).

        variant : « V1 » empreintes du guide telles quelles, « V2 » empreinte de l'acteur,
        « V3 » moitié acteur, moitié voix.
        """
        import torch
        import torch.nn.functional as F
        from chatterbox.models.s3tokenizer import drop_invalid_tokens
        from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer
        from chatterbox.models.t3.modules.cond_enc import T3Cond
        from chatterbox.mtl_tts import punc_norm

        t3, hp = self.t3, self.t3.hp
        etok, espk, ntok, nspk = actor
        nrm = lambda v: F.normalize(v, dim=1)  # noqa: E731
        if variant == "V3":
            espk, nspk = nrm(nrm(espk) + nrm(voice.speaker)), nrm(nrm(nspk) + nrm(voice.speaker))

        def cond(spk, tok, ex):
            return T3Cond(speaker_emb=spk, cond_prompt_speech_tokens=tok,
                          emotion_adv=float(ex) * torch.ones(1, 1, 1)).to(device=self.device)

        tt = self.tokenizer.text_to_tokens(punc_norm(text), language_id=model_language(language)).to(self.device)
        tt = F.pad(F.pad(tt, (1, 0), value=hp.start_text_token), (0, 1), value=hp.stop_text_token)
        eos, out = hp.stop_speech_token, []
        kw = dict(use_cache=True, output_attentions=True, output_hidden_states=True, return_dict=True)
        gen = None
        if rng is not None:
            gen = torch.Generator(device="cpu").manual_seed(rng.randrange(2 ** 31))
        try:
            with torch.inference_mode():
                init = torch.full((2, 1), hp.start_speech_token, dtype=torch.long, device=self.device)
                bos = t3.speech_emb(init[:1]) + t3.speech_pos_emb.get_fixed_embedding(0)
                a, lc = t3.prepare_input_embeds(t3_cond=cond(espk, etok, exaggeration),
                                                text_tokens=torch.cat([tt, tt]), speech_tokens=init,
                                                cfg_weight=1.0)
                b, _ = t3.prepare_input_embeds(t3_cond=cond(nspk, ntok, 0.5), text_tokens=tt,
                                               speech_tokens=init[:1], cfg_weight=0.0)
                an = AlignmentStreamAnalyzer(t3.tfmr, None, text_tokens_slice=(lc, lc + tt.shape[1]),
                                             eos_idx=eos)
                o = t3.tfmr(inputs_embeds=torch.cat([torch.cat([a, b]), bos.expand(3, -1, -1)], 1), **kw)
                for i in range(1000):
                    e, u, n = t3.speech_head(o.hidden_states[-1][:, -1]).split(1)
                    base = e + cfg_weight * (e - u)
                    base[:, 6561:eos] = -1e4
                    base[:, eos + 1:] = -1e4
                    base = an.step(base, next_token=out[-1] if out else None)
                    pb = torch.softmax(base.float() / temperature, -1)
                    lg = (base + guidance * (e - n)).masked_fill(pb < 0.02 * pb.max(), -1e4)
                    if out:  # pénalité de répétition
                        rec = torch.tensor([sorted(set(out))], device=self.device)
                        sc = lg.gather(1, rec)
                        lg = lg.scatter(1, rec, torch.where(sc < 0, sc * 1.2, sc / 1.2))
                    p = torch.softmax(lg.float() / temperature, -1)
                    p = torch.where(p < 0.05 * p.max(), 0.0, p)
                    k = torch.multinomial((p / p.sum()).cpu(), 1, generator=gen).to(self.device)
                    if k.item() == eos:
                        break
                    out.append(k.item())
                    x = t3.speech_emb(k) + t3.speech_pos_emb.get_fixed_embedding(i + 1)
                    o = t3.tfmr(inputs_embeds=x.expand(3, -1, -1), past_key_values=o.past_key_values, **kw)
                if len(out) < 6:
                    return np.zeros(int(SR * 0.1), dtype=np.float32)
                tok = drop_invalid_tokens(torch.tensor(out, device=self.device)).to(self.device)
                wav = self.s3gen.inference(speech_tokens=tok, ref_dict=dict(voice.gen))[0]
        finally:
            _drop_attention_spies(t3.tfmr)
        wav = wav.squeeze(0).float().cpu().numpy()
        return np.asarray(wav[: max(1, tok.numel() - 1) * (SR // 25)], dtype=np.float32)
