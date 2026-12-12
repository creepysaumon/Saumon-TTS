"""Variations de voix demandées dans le chat : « !tts (angry) texte ».

Deux familles :
  * les ÉMOTIONS ((angry), (sad), (fear)...) sont jouées par le modèle de voix lui-même.
    Il prolonge un « extrait-guide » où quelqu'un joue vraiment l'émotion (l'extrait
    fourni par le streamer pour cette voix, sinon un extrait d'acteur livré avec
    l'appli) et en garde le jeu, avec le timbre de la voix clonée. Un réglage
    d'intensité (« exagération ») pousse plus ou moins le jeu. Aucun traitement du son.
  * les EFFETS ((robot), (demon), (helium), (radio), (echo)) sont, eux, des effets
    sonores appliqués après la synthèse, comme demandé.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .i18n import tr

Effect = Callable[[np.ndarray, int], np.ndarray]


# --------------------------------------------------------------------------- outils audio
def _normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.abs(audio).max()) if audio.size else 0.0
    return (audio / m * peak).astype(np.float32) if m > 0 else audio.astype(np.float32)


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0


def _match_loudness(audio: np.ndarray, ref: np.ndarray, gain: float = 1.0) -> np.ndarray:
    r, a = _rms(ref), _rms(audio)
    if a <= 0 or r <= 0:
        return audio.astype(np.float32)
    out = audio * (r / a * gain)
    m = float(np.abs(out).max())
    return (out / m * 0.98 if m > 0.98 else out).astype(np.float32)


def _butter(audio: np.ndarray, sr: int, cutoff, btype: str, order: int = 4) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    if audio.size < 64:
        return audio
    sos = butter(order, cutoff, btype=btype, fs=sr, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def pitch_shift(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    if not semitones or audio.size < 2048:
        return audio
    import librosa

    return librosa.effects.pitch_shift(audio.astype(np.float32), sr=sr, n_steps=semitones).astype(np.float32)


def robot_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix de robot : modulation en anneau + résonance métallique."""
    t = np.arange(audio.size) / sr
    out = audio * np.sin(2 * np.pi * 70 * t)
    out = 0.6 * out + 0.4 * audio
    delay = int(sr * 0.006)
    res = out.copy()
    for i in range(1, 6):  # peigne : écho très court répété = son métallique
        d = delay * i
        if d < res.size:
            res[d:] += out[:-d] * (0.55 ** i)
    return _match_loudness(res, audio)


def demon_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix de démon : très grave, doublée d'une octave plus bas."""
    low = pitch_shift(audio, sr, -6)
    lower = pitch_shift(audio, sr, -12)
    out = low + 0.6 * lower
    out = out + 0.5 * _butter(out, sr, 200, "lowpass", order=2)
    drive = 1.8
    out = np.tanh(_normalize(out, 1.0) * drive) / np.tanh(drive)
    return _match_loudness(out, audio, 1.1)


def helium_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    return _match_loudness(pitch_shift(audio, sr, 7), audio)


def radio_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Talkie-walkie / téléphone : bande étroite, saturé, avec un léger souffle."""
    out = _butter(audio, sr, (350, 3200), "bandpass")
    drive = 4.0
    out = np.tanh(_normalize(out, 1.0) * drive) / np.tanh(drive)
    rng = np.random.default_rng(42)
    out = out + _butter(rng.normal(0, 0.02, out.size).astype(np.float32), sr, (500, 4000), "bandpass", 2)
    burst = np.zeros(int(sr * 0.08), dtype=np.float32)
    burst[:] = rng.normal(0, 0.15, burst.size)  # « kshh » du bouton au début et à la fin
    out = np.concatenate([burst, out, burst * 0.7])
    return _normalize(out, 0.9)


def echo_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Cathédrale : longue réverbération + quelques échos."""
    from scipy.signal import fftconvolve

    rng = np.random.default_rng(3)
    length = int(sr * 2.8)
    t = np.arange(length) / sr
    ir = rng.normal(0, 1, length) * np.exp(-t * 2.4)
    ir = _butter(ir.astype(np.float32), sr, 5000, "lowpass", 2)
    ir[0] = 0
    for delay, gain in ((0.18, 0.5), (0.37, 0.3), (0.6, 0.18)):
        ir[int(sr * delay)] += gain * 8
    ir /= np.sqrt(np.sum(ir ** 2)) or 1
    wet = fftconvolve(audio, ir)[: audio.size + length]
    dry = np.pad(audio, (0, wet.size - audio.size))
    out = 0.65 * dry + 0.55 * _normalize(wet, float(np.abs(audio).max() or 1))
    return _normalize(out, 0.95)


# --------------------------------------------------------------------------- texte
_END_RE = re.compile(r"[.…]*\s*$")


def exclaim(text: str) -> str:
    """Termine les phrases par « ! » : le modèle hausse le ton (colère, cri)."""
    text = re.sub(r"\.(\s|$)", r"!\1", text.strip())
    if not text.endswith(("!", "?")):
        text = _END_RE.sub("", text) + "!"
    return text


# --------------------------------------------------------------------------- catalogue
@dataclass(frozen=True)
class Style:
    key: str
    label: str                       # nom affiché (français)
    aliases: tuple[str, ...] = ()
    emotion: bool = True             # jouée par le modèle (sinon : effet sonore)
    # Émotions : comment le modèle la joue
    prompt: str = ""                 # extrait d'acteur livré (assets/emotions/<prompt>_<m|f>.ogg)
    exaggeration: float = 0.5        # intensité du jeu (0,25 calme .. 2 extrême)
    cfg: float = 0.3                 # guidage : bas = suit davantage le jeu de l'extrait-guide
    temperature: float = 0.0         # ajouté à la température réglée
    guidance: float = 1.5            # guidage d'émotion : amplifie l'écart ému / neutre du guide
    variant: str = "V2"              # empreinte de jeu : V2 acteur, V3 moitié acteur moitié voix
    classic_strength: float = 1.0    # moteur classique : part de l'écart ému / neutre ajoutée
    text: Callable[[str], str] | None = None
    # Effets sonores
    speed: float = 1.0               # multiplie la vitesse réglée dans les paramètres
    effect: Effect | None = None
    names: tuple[str, ...] = field(init=False, default=())

    def __post_init__(self):
        object.__setattr__(self, "names", (self.key, *self.aliases))


STYLES: dict[str, Style] = {
    s.key: s
    for s in (
        # Réglages issus du banc d'essai (4 voix, juge d'émotions emotion2vec validé en français).
        Style("angry", "Énervée", ("colere", "enerve", "rage", "angery"),
              prompt="angry", exaggeration=1.0, guidance=1.5, variant="V2", text=exclaim),
        Style("fear", "Apeurée", ("peur", "scared", "afraid"),
              prompt="fear", exaggeration=1.0, guidance=3.0, variant="V3"),
        Style("asmr", "Chuchotée (ASMR)", ("whisper", "chuchote", "chut"),
              prompt="asmr", exaggeration=1.0, guidance=3.0, variant="V3"),
        Style("happy", "Joyeuse", ("joie", "joyeux", "content", "heureux", "joy"),
              prompt="happy", exaggeration=1.0, guidance=3.0, variant="V2"),
        Style("sad", "Triste", ("triste", "tristesse"),
              prompt="sad", exaggeration=1.0, guidance=1.5, variant="V2"),
        Style("surprised", "Surprise", ("surprise", "surpris", "wow"),
              prompt="surprised", exaggeration=1.0, guidance=3.0, variant="V3"),
        Style("cry", "En pleurs", ("pleure", "pleurs", "crying", "sob"),
              prompt="cry", exaggeration=1.0, guidance=1.5, variant="V2"),
        Style("shout", "Qui crie", ("crie", "cri", "yell", "scream"),
              prompt="shout", exaggeration=1.0, guidance=3.0, variant="V3", text=exclaim),
        # Effets sonores : appliqués au son, comme demandé.
        Style("robot", "Robot", ("robotique",), effect=robot_effect, emotion=False),
        Style("demon", "Démon", ("diable", "devil"), speed=0.92, effect=demon_effect, emotion=False),
        Style("helium", "Hélium", ("aigu", "chipmunk"), speed=1.08, effect=helium_effect, emotion=False),
        Style("radio", "Radio", ("talkie", "telephone", "tel"), effect=radio_effect, emotion=False),
        Style("echo", "Écho", ("cathedrale", "reverb"), effect=echo_effect, emotion=False),
    )
}

MAX_STYLES_PER_MESSAGE = 3


def _norm(word: str) -> str:
    s = unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


_LOOKUP = {_norm(name): s.key for s in STYLES.values() for name in s.names}
_TAG_RE = re.compile(r"^\s*\(([^()]{1,20})\)")


def find_style(word: str) -> Style | None:
    key = _LOOKUP.get(_norm(word))
    return STYLES[key] if key else None


NORMAL_ALIASES = ("normal", "normale", "neutre", "reset")
_NORMAL = {_norm(a) for a in NORMAL_ALIASES}
_ANY_TAG_RE = re.compile(r"\(([^()]{1,40})\)")
MAX_TAGS_PER_MESSAGE = 12

# Changement de voix et de langue : (vox:bob), (lang:en)
_VOICE_KEYS = {"vox", "voix", "voice", "v"}
_LANG_KEYS = {"lang", "langue", "language", "lg"}
LANGUAGE_ALIASES = {
    "fr": ("francais", "french", "france"),
    "en": ("anglais", "english", "eng", "uk", "us"),
    "es": ("espagnol", "spanish", "espanol", "castellano"),
    "de": ("allemand", "german", "deutsch"),
    "it": ("italien", "italian", "italiano"),
    "pt": ("portugais", "portuguese", "portugues", "br"),
    "pl": ("polonais", "polish", "polski"),
    "tr": ("turc", "turkish", "turkce"),
    "ru": ("russe", "russian", "russkiy"),
    "nl": ("neerlandais", "dutch", "nederlands", "hollandais"),
    "ar": ("arabe", "arabic"),
    "zh": ("chinois", "chinese", "mandarin", "zh-cn", "cn"),
    "ko": ("coreen", "korean", "kr"),
    "ja": ("japonais", "japanese", "jp"),
    "hi": ("hindi", "hindou"),
    "da": ("danois", "danish", "dansk", "dk"),
    "el": ("grec", "greek", "ellinika", "gr"),
    "fi": ("finnois", "finnish", "suomi"),
    "he": ("hebreu", "hebrew", "ivrit", "il"),
    "ms": ("malais", "malay", "melayu", "indonesien", "indonesian", "indonesia", "id"),
    "no": ("norvegien", "norwegian", "norsk", "nb"),
    "sv": ("suedois", "swedish", "svenska", "se"),
    "sw": ("swahili", "kiswahili"),
}
_LANG_LOOKUP = {_norm(code): code for code in LANGUAGE_ALIASES}
_LANG_LOOKUP.update({_norm(a): code for code, names in LANGUAGE_ALIASES.items() for a in names})


def find_language(word: str) -> str | None:
    """Code de langue du modèle (« en », « zh »...) à partir d'un code ou d'un nom."""
    return _LANG_LOOKUP.get(_norm(word))


def _split_param(word: str) -> tuple[str, str] | None:
    head, sep, value = word.partition(":")
    if not sep or not value.strip():
        return None
    return _norm(head), value.strip()


def classify(word: str) -> tuple[str, str] | None:
    """(« style », clé), (« sound », nom), (« normal », « normal »), (« voice », nom tapé),
    (« lang », code) ou None si inconnu."""
    from .sounds import SOUND_ALIASES

    param = _split_param(word)
    if param:
        key, value = param
        if key in _VOICE_KEYS:
            return "voice", value
        if key in _LANG_KEYS:
            return "lang", find_language(value) or ""  # "" : langue inconnue, balise retirée
        return None
    w = _norm(word)
    if w in _NORMAL:
        return "normal", "normal"
    if w in SOUND_ALIASES:
        return "sound", SOUND_ALIASES[w]
    key = _LOOKUP.get(w)
    return ("style", key) if key else None


def is_tag(word: str) -> bool:
    """Vrai pour un mot qui est une balise connue, ex. « (fart) » ou « (angry) »."""
    m = _ANY_TAG_RE.fullmatch(word.strip())
    return bool(m and classify(m.group(1)))


def parse_styles(text: str) -> tuple[list[str], str]:
    """Retire les « (variation) » en tête du texte. Retourne (clés, texte restant).

    Les bruitages « (fart) » en tête restent dans le texte. Une parenthèse inconnue est
    laissée dans le texte (elle sera lue).
    """
    keys: list[str] = []
    kept = ""
    while True:
        m = _TAG_RE.match(text)
        if not m:
            break
        found = classify(m.group(1))
        if found is None:
            break
        kind, key = found
        if kind in ("sound", "voice", "lang"):  # restent dans le texte, à leur place
            kept += m.group(0).strip() + " "
        elif kind == "normal":
            keys = []
        elif key not in keys and len(keys) < MAX_STYLES_PER_MESSAGE:
            keys.append(key)
        text = text[m.end():]
    return keys, (kept + text.lstrip()).strip()


def normalize_inline(text: str, resolve_voice=None) -> str:
    """Écrit les balises connues sous leur nom officiel (« (colère) » -> « (angry) »,
    « (lang:anglais) » -> « (lang:en) ») et en limite le nombre (bruitages : 5, toutes
    balises : 12). Les inconnues ne bougent pas.

    resolve_voice(nom tapé) -> nom exact de la voix, ou None : une voix inconnue est retirée
    (sans resolve_voice, toutes les balises de voix sont retirées).
    """
    from .sounds import MAX_SOUNDS_PER_MESSAGE

    counts = {"sound": 0, "all": 0}

    def repl(m):
        found = classify(m.group(1))
        if found is None:
            return m.group(0)
        kind, key = found
        if kind == "voice":
            name = resolve_voice(key) if resolve_voice else None
            if not name:
                return " "
            key = f"vox:{name}"
        elif kind == "lang":
            if not key:
                return " "
            key = f"lang:{key}"
        counts["all"] += 1
        if kind == "sound":
            counts["sound"] += 1
            if counts["sound"] > MAX_SOUNDS_PER_MESSAGE:
                return " "
        if counts["all"] > MAX_TAGS_PER_MESSAGE:
            return " "
        return f" ({key}) "

    return _ANY_TAG_RE.sub(repl, text)


def untag(text: str) -> str:
    """Variations désactivées : « (fart) » devient le simple mot « fart » ; les balises de
    voix et de langue sont retirées."""
    def repl(m):
        found = classify(m.group(1))
        if not found:
            return m.group(0)
        return " " if found[0] in ("voice", "lang") else f" {m.group(1)} "

    return _ANY_TAG_RE.sub(repl, text)


@dataclass(frozen=True)
class Segment:
    styles: tuple[str, ...]
    kind: str    # "text" | "sound"
    value: str   # texte à dire ou nom du bruitage
    voice: str | None = None  # None : voix du message
    lang: str | None = None   # None : langue de la voix


def segments(text: str, initial=()) -> list[Segment]:
    """Découpe un message en morceaux, chacun avec ses variations.

    Des balises qui se suivent forment un groupe qui remplace les variations en cours :
    « (fear) j'ai peur (angry) attaque » -> peur puis colère. (normal) revient à la voix
    normale. Les bruitages se jouent là où ils sont, sans couper un groupe.
    (vox:nom) et (lang:code) changent la voix et la langue pour la suite, sans toucher aux
    variations ; (normal) ne les annule pas.
    """
    current: list[str] = [k for k in initial if k in STYLES][:MAX_STYLES_PER_MESSAGE]
    voice: str | None = None
    lang: str | None = None
    in_group = False
    out: list[Segment] = []
    pos = 0

    def flush_text(chunk: str):
        nonlocal in_group
        chunk = chunk.strip()
        if chunk:
            out.append(Segment(tuple(current), "text", chunk, voice, lang))
            in_group = False

    for m in _ANY_TAG_RE.finditer(text):
        found = classify(m.group(1))
        if found is None:
            continue
        flush_text(text[pos:m.start()])
        pos = m.end()
        kind, key = found
        if kind == "sound":
            out.append(Segment(tuple(current), "sound", key, voice, lang))
            continue
        if kind == "voice":
            voice = key
            continue
        if kind == "lang":
            lang = key or lang
            continue
        if not in_group:
            current = []
            in_group = True
        if kind == "style" and key not in current and len(current) < MAX_STYLES_PER_MESSAGE:
            current.append(key)
    flush_text(text[pos:])
    return out


def used_styles(text: str, initial=()) -> list[str]:
    """Toutes les variations utilisées dans le message, dans l'ordre (pour l'affichage)."""
    keys: list[str] = []
    for seg in segments(text, initial):
        for k in seg.styles:
            if k not in keys:
                keys.append(k)
    return keys


def get_styles(keys) -> list[Style]:
    return [STYLES[k] for k in keys or () if k in STYLES]


def apply_text(text: str, keys) -> str:
    for s in get_styles(keys):
        if s.text:
            text = s.text(text)
    return text


def apply_effects(audio: np.ndarray, sr: int, keys) -> np.ndarray:
    """Effets sonores seulement : les émotions sont déjà dans la voix."""
    for s in get_styles(keys):
        if not s.emotion and s.effect is not None:
            audio = s.effect(audio, sr)
    return audio.astype(np.float32)


def effective_speed(speed: float, keys) -> float:
    for s in get_styles(keys):
        speed *= s.speed
    return max(0.5, min(2.0, speed))


def generation_params(temperature: float, expressiveness: float, keys, origin: str = "") -> dict:
    """Réglages du modèle pour un morceau : intensité du jeu, guidage, température.

    Sans émotion : l'intensité réglée par le streamer (copie des intonations de la voix).
    Avec un extrait d'émotion propre à la voix, il porte déjà l'émotion : on pousse un
    peu moins.
    """
    emotions = [s for s in get_styles(keys) if s.emotion]
    ex, cfg = float(expressiveness), 0.5
    guidance, variant = 0.0, ""
    if emotions:
        first = emotions[0]
        ex = max(s.exaggeration for s in emotions)
        if origin == "voice":
            ex = max(float(expressiveness), ex * 0.8)
        cfg = first.cfg
        temperature += first.temperature
        guidance = first.guidance
        variant = first.variant if origin == "asset" else "V1"  # extrait propre : sa voix
    return {
        "exaggeration": round(max(0.25, min(2.0, ex)), 3),
        "cfg_weight": round(max(0.0, min(1.0, cfg)), 3),
        "temperature": round(max(0.3, min(1.2, float(temperature))), 3),
        "guidance": round(max(0.0, min(3.0, guidance)), 3),
        "variant": variant,
    }


def describe(keys) -> str:
    return ", ".join(tr(s.label).lower() for s in get_styles(keys))
