"""Lecture et écriture de config.json.

Aucun identifiant n'est nécessaire : la lecture du chat (Twitch, Kick, YouTube,
TikTok) se fait en lecture seule, sans compte. Seul le nom de la chaîne est demandé.
"""

from __future__ import annotations

import copy
import json
import locale
import logging
import shutil
import time

from .paths import CONFIG_PATH, write_text_atomic

log = logging.getLogger(__name__)

DEFAULT_CONFIG: dict = {
    "twitch": {
        "channel": "",            # nom de ta chaîne, ex. "monpseudo"
    },
    "kick": {"channel": ""},      # nom de ta chaîne Kick
    "youtube": {"channel": ""},   # @chaîne, lien de la chaîne ou lien du live
    "tiktok": {"channel": ""},    # @pseudo TikTok
    "chat": {
        "auto_connect": True,     # se connecte au démarrage à toutes les chaînes remplies
        "auto_connect_asked": True,  # réglage passé à « oui » une fois, en 0.3.2
    },
    "tts": {
        "command": "!tts",        # commande déclenchant la lecture
        "skip_command": "!ttsskip",  # commande (modos/streamer) pour couper la lecture en cours
        "default_voice": "",      # nom de la voix par défaut
        "allow_voice_choice": True,  # autorise la syntaxe "!tts voix: texte"
        "allow_styles": True,     # autorise les variations "!tts (angry) texte"
        "permission": "everyone",  # everyone | subscriber | vip | moderator | broadcaster
        "max_chars": 200,
        "user_cooldown_s": 15,
        "max_queue": 10,
        "read_username": False,   # lit "pseudo dit : ..." avant le message
        "strip_emotes": True,
        "strip_links": True,
        "ignored_users": ["nightbot", "streamelements", "streamlabs", "moobot", "fossabot", "botrix",
                          "kickbot"],
        "banned_words": [],
    },
    "audio": {
        "output_device": None,    # nom de la sortie ; None = celle du système
        "volume": 0.9,
        "speed": 1.0,
        "temperature": 0.8,       # moteur classique seulement
        "keep_open": False,       # sortie audio gardée ouverte entre les messages
    },
    "model": {
        "device": "auto",         # auto | cuda (NVIDIA/AMD) | xpu (Intel) | mps (Apple) | cpu
        "license_accepted": False,
    },
    "ui": {
        "language": "auto",       # auto (langue du système) | fr | en | zh | hi | es | ar | bn | pt | id | ur
    },
    "updates": {
        "check_on_start": True,   # cherche une nouvelle version sur GitHub au démarrage
        "skipped_version": "",    # version pour laquelle « Ignorer cette version » a été choisi
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


# Ce qui a été réparé à la lecture, à montrer à l'utilisateur : ("unreadable", [], copie) ou
# ("values", ["tts.max_chars", ...], copie). copie : nom du fichier gardé, None si la copie a échoué.
NOTICES: list[tuple[str, list[str], str | None]] = []

_not_backed_up = False  # fichier illisible dont la copie a échoué : surtout ne pas l'écraser

# Valeurs numériques acceptées (plus larges que l'interface : le fichier se modifie aussi à la main).
_LIMITS = {
    "tts.max_chars": (0, 1_000_000), "tts.user_cooldown_s": (0, 1_000_000), "tts.max_queue": (0, 1_000_000),
    "audio.volume": (0.0, 100.0), "audio.speed": (0.1, 10.0), "audio.temperature": (0.01, 10.0),
}
_CHOICES = {"tts.permission": ("everyone", "subscriber", "vip", "moderator", "broadcaster")}


def _checked(key: str, default, value):
    """La valeur, convertie si c'est sans risque ("200" -> 200). Lève ValueError si elle est inutilisable."""
    if key == "audio.output_device":
        if value is None or isinstance(value, str) or type(value) is int:
            return value
    elif isinstance(default, bool):
        if isinstance(value, bool):
            return value
    elif isinstance(default, (int, float)):
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            number = float(value)
            low, high = _LIMITS[key]
            if low <= number <= high:  # faux aussi pour nan
                return type(default)(number)
    elif isinstance(default, list):
        if isinstance(value, list) and all(isinstance(v, (str, int, float)) for v in value):
            return [str(v) for v in value]
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):  # une chaîne nommée 12345
        value = str(value)
        if value in _CHOICES.get(key, (value,)):
            return value
    raise ValueError(key)


def _repair(cfg: dict) -> list[str]:
    """Remet à leur valeur par défaut les réglages inutilisables. Retourne leurs noms."""
    bad = []
    for section, defaults in DEFAULT_CONFIG.items():
        if not isinstance(cfg[section], dict):
            cfg[section] = copy.deepcopy(defaults)
            bad.append(section)
            continue
        for name, default in defaults.items():
            key = f"{section}.{name}"
            try:
                cfg[section][name] = _checked(key, default, cfg[section][name])
            except (ValueError, OverflowError):
                cfg[section][name] = copy.deepcopy(default)
                bad.append(key)
    return bad


def _parse(raw: bytes) -> dict:
    try:
        text = raw.decode("utf-8-sig")  # -sig : le Bloc-notes peut ajouter une marque au début
    except UnicodeDecodeError:
        text = raw.decode(locale.getpreferredencoding(False))  # Bloc-notes, « ANSI »
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("ce n'est pas un objet JSON")
    return data


def _notice(kind: str, names: list[str], kept: str | None) -> None:
    if (kind, names, kept) not in NOTICES:
        NOTICES.append((kind, names, kept))


def _keep_copy() -> str | None:
    """Garde le fichier actuel à côté, avant de le remplacer. Retourne le nom de la copie."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    try:
        copy_path, n = CONFIG_PATH.with_name(f"config.abime-{stamp}.json"), 2
        while copy_path.exists():
            copy_path, n = CONFIG_PATH.with_name(f"config.abime-{stamp}-{n}.json"), n + 1
        shutil.copyfile(CONFIG_PATH, copy_path)
        return copy_path.name
    except OSError as exc:
        log.error("Copie de config.json impossible : %s", exc)
        return None


def load_config() -> dict:
    global _not_backed_up
    if CONFIG_PATH.exists():
        try:
            data = _parse(CONFIG_PATH.read_bytes())
        except (OSError, ValueError) as exc:  # ValueError : JSON ou encodage invalide
            kept = _keep_copy()
            _not_backed_up = kept is None
            log.error("config.json illisible (%s), valeurs par défaut utilisées (copie : %s)", exc, kept)
            _notice("unreadable", [], kept)
        else:
            _not_backed_up = False
            cfg = _merge(DEFAULT_CONFIG, data)
            bad = _repair(cfg)
            # Avant la 0.3.2, la connexion au démarrage était décochée d'office : on l'active une
            # fois. Décochée ensuite dans l'interface, elle le reste.
            chat = data.get("chat")
            if not (isinstance(chat, dict) and chat.get("auto_connect_asked")):
                cfg["chat"]["auto_connect"] = True
            cfg["twitch"].pop("auto_connect", None)  # son emplacement dans les premières versions
            if bad:
                kept = _keep_copy()
                log.error("Réglages invalides remis par défaut : %s (copie : %s)", ", ".join(bad), kept)
                _notice("values", bad, kept)
                if kept:
                    save_config(cfg)
            return cfg
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    save_config(cfg)
    return cfg


def save_config(cfg: dict) -> None:
    global _not_backed_up
    if _not_backed_up:
        if CONFIG_PATH.exists() and _keep_copy() is None:
            log.error("Réglages non enregistrés : config.json est illisible et n'a pas pu être copié")
            return
        _not_backed_up = False
    write_text_atomic(CONFIG_PATH, json.dumps(cfg, indent=2, ensure_ascii=False))
