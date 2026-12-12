"""Variations de voix demandées dans le chat : « !tts (angry) texte ».

XTTS-v2 ne sait pas jouer une émotion sur commande. Chaque variation combine donc :
  1. un réglage de la génération (vitesse, température) et du texte (ponctuation,
     hésitations), auxquels XTTS est sensible ;
  2. un traitement du son après la synthèse (chuchotement, voix tendue, tremblement) ;
  3. si le streamer a ajouté un extrait de la voix jouant cette émotion
     (config/voices/<voix>/styles/<variation>/), XTTS imite le ton de cet extrait :
     c'est le rendu le plus naturel, et le traitement du son est alors allégé.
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


def vibrato(audio: np.ndarray, sr: int, rate: float, depth_s: float, jitter: float = 0.0,
            seed: int = 0) -> np.ndarray:
    """Fait trembler la hauteur (ligne à retard modulée). depth_s : amplitude du retard."""
    n = audio.size
    if n == 0:
        return audio
    t = np.arange(n) / sr
    phase = 2 * np.pi * rate * t
    if jitter:
        rng = np.random.default_rng(seed)
        # dérive lente et irrégulière de la fréquence du tremblement
        drift = np.cumsum(rng.normal(0, jitter, n)) / sr
        phase = phase + 2 * np.pi * drift
    delay = depth_s * (1 + np.sin(phase)) * sr
    idx = np.clip(np.arange(n) - delay, 0, n - 1)
    return np.interp(idx, np.arange(n), audio).astype(np.float32)


def tremolo(audio: np.ndarray, sr: int, rate: float, depth: float) -> np.ndarray:
    t = np.arange(audio.size) / sr
    return (audio * (1 - depth / 2 + depth / 2 * np.sin(2 * np.pi * rate * t))).astype(np.float32)


# --------------------------------------------------------------------------- effets
def whisper_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Chuchotement : on garde l'enveloppe du spectre (les voyelles, les consonnes) mais on
    remplace la vibration des cordes vocales par du souffle."""
    from scipy.signal import istft, stft

    if audio.size < 1024:
        return audio
    nper = 1024
    _, _, spec = stft(audio, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    mag = np.abs(spec)
    # Lisse le spectre en fréquence pour effacer les harmoniques (la hauteur de la voix).
    width = 9
    kernel = np.ones(width) / width
    env = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, mag)
    rng = np.random.default_rng(1234)
    noise = np.exp(1j * rng.uniform(0, 2 * np.pi, env.shape))
    _, out = istft(env * noise, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    out = out[: audio.size].astype(np.float32)
    if out.size < audio.size:
        out = np.pad(out, (0, audio.size - out.size))
    out = _butter(out, sr, 250, "highpass")
    # Souffle plus présent dans les aigus, comme un micro collé à la bouche.
    out = out + 0.6 * _butter(out, sr, 3000, "highpass", order=2)
    return _match_loudness(out, audio, 0.8)


def angry_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix énervée : un peu plus aiguë, plus tendue et plus « en avant »."""
    out = pitch_shift(audio, sr, 1.0)
    presence = _butter(out, sr, (1800, 4500), "bandpass", order=2)
    out = out + 0.9 * presence
    drive = 3.0
    out = np.tanh(_normalize(out, 1.0) * drive) / np.tanh(drive)
    return _normalize(out, 0.97)


def fear_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix apeurée : plus aiguë, qui tremble et vacille."""
    out = pitch_shift(audio, sr, 1.5)
    out = vibrato(out, sr, rate=7.0, depth_s=0.0011, jitter=1.5)
    out = tremolo(out, sr, rate=5.5, depth=0.35)
    return _match_loudness(out, audio, 0.9)


def light_whisper_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Avec un vrai extrait chuchoté : juste un peu de douceur."""
    return _match_loudness(_butter(audio, sr, 150, "highpass"), audio, 0.85)


def light_fear_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    return tremolo(vibrato(audio, sr, 6.5, 0.0005, jitter=1.0), sr, 5.0, 0.15)


def happy_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix joyeuse : plus aiguë et plus lumineuse."""
    out = pitch_shift(audio, sr, 1.5)
    out = out + 0.35 * _butter(out, sr, 3500, "highpass", order=2)
    return _match_loudness(out, audio, 1.05)


def sad_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix triste : plus grave, plus sourde et plus faible."""
    out = pitch_shift(audio, sr, -1.5)
    out = _butter(out, sr, 4500, "lowpass")
    out = vibrato(out, sr, rate=4.0, depth_s=0.0004, jitter=0.5)
    return _match_loudness(out, audio, 0.75)


def surprised_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix surprise : nettement plus aiguë, plus claire."""
    out = pitch_shift(audio, sr, 2.5)
    out = out + 0.3 * _butter(out, sr, 2500, "highpass", order=2)
    return _match_loudness(out, audio, 1.05)


def cry_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix en pleurs : hauteur qui se brise, sanglots irréguliers."""
    out = pitch_shift(audio, sr, 1.0)
    out = vibrato(out, sr, rate=5.0, depth_s=0.0022, jitter=3.0, seed=7)
    out = tremolo(out, sr, rate=3.2, depth=0.5)
    out = _butter(out, sr, 5000, "lowpass")
    return _match_loudness(out, audio, 0.85)


def light_cry_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    return tremolo(vibrato(audio, sr, 5.0, 0.0008, jitter=2.0, seed=7), sr, 3.2, 0.2)


def shout_effect(audio: np.ndarray, sr: int) -> np.ndarray:
    """Voix qui crie : plus aiguë, saturée, à fond."""
    out = pitch_shift(audio, sr, 2.0)
    out = out + 1.2 * _butter(out, sr, (1500, 5000), "bandpass", order=2)
    drive = 5.0
    out = np.tanh(_normalize(out, 1.0) * drive) / np.tanh(drive)
    return _normalize(out, 0.99)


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


def angry_text(text: str) -> str:
    """Remplace les points par des points d'exclamation : XTTS parle alors plus fort."""
    text = re.sub(r"\.(\s|$)", r" !\1", text.strip())
    if not text.endswith(("!", "?")):
        text = _END_RE.sub("", text) + " !"
    return text


def fear_text(text: str) -> str:
    """Hésitations : le premier mot bégaie, les virgules deviennent des silences."""
    text = text.strip()
    m = re.match(r"([^\W\d_]+(?:['’][^\W\d_]+)?)", text)
    if m and len(m.group(1)) >= 2:
        word = m.group(1)
        consonant = word[1].isalpha() and word[1].lower() not in "aeiouyéèêëàâîïôûù"
        stem = word[:2] if consonant else word[:1]
        text = f"{stem}... {text}"
    text = text.replace(",", "...")
    if not text.endswith(("!", "?", "…", "...")):
        text = _END_RE.sub("", text) + "..."
    return text


def asmr_text(text: str) -> str:
    return text.strip().replace("!", ".")


def happy_text(text: str) -> str:
    text = text.strip()
    if not text.endswith(("!", "?")):
        text = _END_RE.sub("", text) + " !"
    return text


def sad_text(text: str) -> str:
    text = text.strip().replace("!", ".").replace(",", "...")
    if not text.endswith(("?", "…", "...")):
        text = _END_RE.sub("", text) + "..."
    return text


def surprised_text(text: str) -> str:
    text = text.strip()
    text = _END_RE.sub("", text.rstrip("!?")) + " ?!"
    return "Oh ! " + text


def cry_text(text: str) -> str:
    return fear_text(sad_text(text))


def shout_text(text: str) -> str:
    text = re.sub(r"[.,;]+(\s|$)", r" !\1", text.strip())
    if not text.endswith("!"):
        text = _END_RE.sub("", text.rstrip("?")) + " !"
    return text.replace(" !", " !!") if text.count("!") < 3 else text


# --------------------------------------------------------------------------- catalogue
@dataclass(frozen=True)
class Style:
    key: str
    label: str                       # nom affiché (français)
    aliases: tuple[str, ...] = ()
    speed: float = 1.0               # multiplie la vitesse réglée dans les paramètres
    temperature: float = 0.0         # ajouté à la température réglée
    text: Callable[[str], str] | None = None
    effect: Effect | None = None              # sans extrait d'émotion
    effect_with_sample: Effect | None = None  # avec un extrait d'émotion
    emotion: bool = True             # accepte un extrait d'émotion propre à chaque voix
    names: tuple[str, ...] = field(init=False, default=())

    def __post_init__(self):
        object.__setattr__(self, "names", (self.key, *self.aliases))


STYLES: dict[str, Style] = {
    s.key: s
    for s in (
        Style(
            "angry", "Énervée", ("colere", "enerve", "rage", "angery"),
            speed=1.08, temperature=0.1, text=angry_text, effect=angry_effect,
        ),
        Style(
            "fear", "Apeurée", ("peur", "scared", "afraid"),
            speed=1.1, temperature=0.15, text=fear_text,
            effect=fear_effect, effect_with_sample=light_fear_effect,
        ),
        Style(
            "asmr", "Chuchotée (ASMR)", ("whisper", "chuchote", "chut"),
            speed=0.9, temperature=-0.05, text=asmr_text,
            effect=whisper_effect, effect_with_sample=light_whisper_effect,
        ),
        Style(
            "happy", "Joyeuse", ("joie", "joyeux", "content", "heureux", "joy"),
            speed=1.08, temperature=0.1, text=happy_text, effect=happy_effect,
        ),
        Style(
            "sad", "Triste", ("triste", "tristesse"),
            speed=0.85, temperature=-0.05, text=sad_text, effect=sad_effect,
        ),
        Style(
            "surprised", "Surprise", ("surprise", "surpris", "wow"),
            speed=1.05, temperature=0.1, text=surprised_text, effect=surprised_effect,
        ),
        Style(
            "cry", "En pleurs", ("pleure", "pleurs", "crying", "sob"),
            speed=0.88, temperature=0.15, text=cry_text,
            effect=cry_effect, effect_with_sample=light_cry_effect,
        ),
        Style(
            "shout", "Qui crie", ("crie", "cri", "yell", "scream"),
            speed=1.05, temperature=0.1, text=shout_text, effect=shout_effect,
        ),
        # Effets sonores : appliqués tels quels, sans extrait.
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
    "cs": ("tcheque", "czech", "cestina", "cz"),
    "ar": ("arabe", "arabic"),
    "zh-cn": ("chinois", "chinese", "mandarin", "zh", "cn"),
    "hu": ("hongrois", "hungarian", "magyar"),
    "ko": ("coreen", "korean", "kr"),
    "ja": ("japonais", "japanese", "jp"),
    "hi": ("hindi", "hindou"),
}
_LANG_LOOKUP = {_norm(code): code for code in LANGUAGE_ALIASES}
_LANG_LOOKUP.update({_norm(a): code for code, names in LANGUAGE_ALIASES.items() for a in names})


def find_language(word: str) -> str | None:
    """Code de langue XTTS (« en », « zh-cn »...) à partir d'un code ou d'un nom."""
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


def apply_effects(audio: np.ndarray, sr: int, keys, with_sample: set[str] | None = None) -> np.ndarray:
    with_sample = with_sample or set()
    # Les émotions d'abord, les effets sonores (écho, radio...) ensuite.
    for s in sorted(get_styles(keys), key=lambda s: not s.emotion):
        fx = s.effect_with_sample if s.key in with_sample else s.effect
        if s.key in with_sample and s.effect_with_sample is None:
            fx = None  # l'extrait suffit
        if fx is not None:
            audio = fx(audio, sr)
    return audio.astype(np.float32)


def generation_params(speed: float, temperature: float, keys) -> tuple[float, float]:
    for s in get_styles(keys):
        speed *= s.speed
        temperature += s.temperature
    return max(0.5, min(2.0, speed)), max(0.1, min(1.5, temperature))


def describe(keys) -> str:
    return ", ".join(tr(s.label).lower() for s in get_styles(keys))
