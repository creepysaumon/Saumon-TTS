"""Analyse des messages du chat : commande, choix de voix, filtres et permissions.

Syntaxe :
    !tts texte                -> voix par défaut
    !tts nomdelavoix: texte   -> voix choisie (si elle existe, sinon voix par défaut)
    !tts (angry) texte        -> variation de voix (voir styles.py), cumulables :
    !tts (fear)(echo) nomdelavoix: texte
    !tts (fear) j'ai peur (fart) (angry) attaque ! (normal) ouf
                              -> variations et bruitages n'importe où dans le message
    !tts salut (vox:bob) (lang:en) hello
                              -> change de voix et de langue pour la suite du message
"""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Callable

from .i18n import tr
from .styles import (
    is_tag, normalize_inline, parse_styles, segments, untag, used_styles,
)
from .twitch_chat import ChatMessage
from .voices import find_name

PERMISSION_LEVELS = {
    "everyone": "Tout le monde",
    "subscriber": "Abonnés, VIP et modos",
    "vip": "VIP et modos",
    "moderator": "Modérateurs",
    "broadcaster": "Moi uniquement",
}

# « pseudo dit : message », dans la langue parlée par la voix (pas celle de l'interface).
SAYS = {
    "fr": "{user} dit : {text}", "en": "{user} says: {text}", "es": "{user} dice: {text}",
    "de": "{user} sagt: {text}", "it": "{user} dice: {text}", "pt": "{user} diz: {text}",
    "pl": "{user} mówi: {text}", "tr": "{user} diyor ki: {text}", "ru": "{user} говорит: {text}",
    "nl": "{user} zegt: {text}", "ar": "{user} يقول: {text}",
    "zh": "{user}说：{text}", "ko": "{user}님의 말: {text}",
    "ja": "{user}さん：{text}", "hi": "{user} कहते हैं: {text}",
    "da": "{user} siger: {text}", "el": "Ο/Η {user} λέει: {text}", "fi": "{user} sanoo: {text}",
    "he": "{user} אומר/ת: {text}", "ms": "{user} berkata: {text}", "no": "{user} sier: {text}",
    "sv": "{user} säger: {text}", "sw": "{user} anasema: {text}",
}

_URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(com|fr|net|org|tv|gg|io|be|ly)\b\S*)", re.I)
_SPACES_RE = re.compile(r"\s+")
_REPEAT_RE = re.compile(r"(.)\1{4,}")


@dataclass
class TTSRequest:
    user: str
    display_name: str
    voice: str          # nom de la voix
    text: str           # texte final à lire
    # Variations utilisées (pour l'affichage). Les balises restent dans text, à leur place,
    # ex. « (fear) j'ai peur (fart) (normal) ouf » : c'est le moteur qui les applique.
    styles: list[str] = field(default_factory=list)


def has_permission(msg: ChatMessage, level: str) -> bool:
    if level == "everyone":
        return True
    if level == "subscriber":
        return msg.is_subscriber or msg.is_vip or msg.is_moderator
    if level == "vip":
        return msg.is_vip or msg.is_moderator
    if level == "moderator":
        return msg.is_moderator
    if level == "broadcaster":
        return msg.is_broadcaster
    return False


def strip_emotes(text: str, emotes_tag: str) -> str:
    """Retire les emotes Twitch à l'aide du tag "emotes" (positions en caractères)."""
    if not emotes_tag:
        return text
    ranges = []
    for emote in emotes_tag.split("/"):
        _, _, positions = emote.partition(":")
        for pos in positions.split(","):
            if "-" in pos:
                a, b = pos.split("-")
                ranges.append((int(a), int(b)))
    chars = list(text)
    for a, b in ranges:
        for i in range(a, min(b + 1, len(chars))):
            chars[i] = " "
    return "".join(chars)


def clean_text(text: str, cfg: dict) -> str:
    if cfg.get("strip_links", True):
        text = _URL_RE.sub(" ", text)
    text = _REPEAT_RE.sub(lambda m: m.group(1) * 3, text)
    text = _SPACES_RE.sub(" ", text).strip()
    return text


def contains_banned(text: str, banned: list[str]) -> bool:
    low = text.lower()
    return any(w.strip() and w.strip().lower() in low for w in banned)


# Écritures sans espaces entre les mots : chinois, japonais, coréen, thaï, lao, khmer, birman.
_NO_SPACES_RE = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def _cut_word(word: str, size: int) -> str:
    """Les `size` premiers caractères, sans séparer une lettre de son accent ni couper un émoji."""
    while 0 < size < len(word) and (
            unicodedata.category(word[size])[0] == "M" or "\u200d" in (word[size], word[size - 1])
            or "\U0001f3fb" <= word[size] <= "\U0001f3ff"):
        size -= 1
    return word[:size]


def shorten(text: str, max_chars: int, tags: bool) -> str:
    """Coupe entre deux mots. Un mot plus long que la limite, ou écrit sans espaces (chinois,
    japonais...), est coupé à la limite. Les balises ne comptent pas et restent entières."""
    kept, count = [], 0
    for word in re.findall(r"\([^()]{1,40}\)(?!\S)|\S+", text):
        size = 0 if tags and is_tag(word) else len(word) + 1
        if count + size > max_chars + 1:
            if len(word) > max_chars or _NO_SPACES_RE.search(word):
                kept.append(_cut_word(word, max(0, max_chars - count)))
            break
        kept.append(word)
        count += size
    return " ".join(k for k in kept if k)


def _speakable(text: str) -> bool:
    """Vrai s'il reste quelque chose à dire ou un bruitage à jouer (pas que des balises)."""
    return any(s.kind == "sound" or re.search(r"\w", s.value) for s in segments(text))


class CommandProcessor:
    def __init__(
        self,
        get_config: Callable[[], dict],
        get_voice_names: Callable[[], list[str]],
        get_voice_language: Callable[[str], str] | None = None,
    ):
        self.get_config = get_config
        self.get_voice_names = get_voice_names
        self.get_voice_language = get_voice_language or (lambda name: "fr")
        self._last_use: dict[str, float] = {}
        self._lock = threading.Lock()  # appelé par les threads de plusieurs chats à la fois

    def is_skip(self, msg: ChatMessage) -> bool:
        cmd = self.get_config()["tts"].get("skip_command", "").strip().lower()
        return bool(cmd) and msg.text.strip().lower() == cmd and msg.is_moderator

    def process(self, msg: ChatMessage) -> tuple[TTSRequest | None, str]:
        """Retourne (requête, raison). requête est None si le message est ignoré."""
        with self._lock:
            return self._process(msg)

    def _process(self, msg: ChatMessage) -> tuple[TTSRequest | None, str]:
        cfg = self.get_config()["tts"]
        command = cfg["command"].strip().lower()
        raw = msg.text.strip()
        if not command:
            return None, ""
        head, _, body = raw.partition(" ")
        if head.lower() != command:
            return None, ""
        if msg.user in {u.strip().lower() for u in cfg.get("ignored_users", [])}:
            return None, tr("{user} est ignoré", user=msg.display_name)
        if not has_permission(msg, cfg.get("permission", "everyone")):
            return None, tr("{user} n'a pas la permission", user=msg.display_name)

        cooldown = float(cfg.get("user_cooldown_s", 0))
        now = time.monotonic()
        user_key = f"{msg.platform}:{msg.user}"  # "alice" sur Kick n'est pas "alice" sur Twitch
        if cooldown > 0 and not msg.is_moderator:
            last = self._last_use.get(user_key)
            if last is not None and now - last < cooldown:
                return None, tr("{user} est en cooldown", user=msg.display_name)

        # Le tag "emotes" est calculé sur le message complet : on retire les emotes
        # avant de couper la commande.
        if cfg.get("strip_emotes", True):
            stripped = strip_emotes(msg.text, msg.tags.get("emotes", ""))
            _, _, body = stripped.strip().partition(" ")

        styles: list[str] = []
        allow_styles = cfg.get("allow_styles", True)
        if allow_styles:
            styles, body = parse_styles(body)

        voice_names = self.get_voice_names()
        voice = cfg.get("default_voice") or (voice_names[0] if voice_names else "")
        allow_choice = cfg.get("allow_voice_choice", True)
        if allow_choice and ":" in body and not body.lstrip().startswith("("):
            candidate, _, rest = body.partition(":")
            if name := find_name(voice_names, candidate):
                voice, body = name, rest
        if allow_styles:
            more, body = parse_styles(body)
            styles += [s for s in more if s not in styles]

        if not voice:
            return None, tr("aucune voix n'est créée")
        if allow_styles:
            # Les variations du début sont remises en tête du texte : le moteur lit tout
            # le message, balises comprises, ex. « (fear) j'ai peur (fart) (normal) ouf ».
            resolve = (lambda name: find_name(voice_names, name)) if allow_choice else None
            body = normalize_inline(" ".join(f"({k})" for k in styles) + " " + body, resolve)
        else:  # variations désactivées : « (fart) » est lu comme un mot
            body = untag(body)
        text = clean_text(body, cfg)
        if not text or (allow_styles and not _speakable(text)):
            return None, ""
        if contains_banned(text, cfg.get("banned_words", [])):
            return None, tr("message de {user} filtré (mot interdit)", user=msg.display_name)
        max_chars = int(cfg.get("max_chars", 200))
        if max_chars > 0 and len(text) > max_chars:
            text = shorten(text, max_chars, allow_styles)
            if not text or (allow_styles and not _speakable(text)):
                return None, ""
        if cfg.get("read_username"):
            says = SAYS.get(self.get_voice_language(voice), SAYS["en"])
            text = says.format(user=msg.display_name, text=text)

        self._last_use[user_key] = now
        shown = used_styles(text) if allow_styles else []
        return TTSRequest(msg.user, msg.display_name, voice, text, shown), ""
