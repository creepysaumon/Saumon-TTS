"""Lecture et écriture de config.json.

Aucun identifiant n'est nécessaire : la lecture du chat (Twitch, Kick, YouTube,
TikTok) se fait en lecture seule, sans compte. Seul le nom de la chaîne est demandé.
"""

from __future__ import annotations

import copy
import json
import logging

from .paths import CONFIG_PATH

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
        "output_device": None,    # None = périphérique par défaut du système
        "volume": 0.9,
        "speed": 1.0,
        "temperature": 0.8,       # moteur classique seulement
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


def load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            cfg = _merge(DEFAULT_CONFIG, data)
            # Avant la 0.3.2, la connexion au démarrage était décochée d'office : on l'active une
            # fois. Décochée ensuite dans l'interface, elle le reste.
            chat = data.get("chat")
            if not (isinstance(chat, dict) and chat.get("auto_connect_asked")):
                cfg["chat"]["auto_connect"] = True
            cfg["twitch"].pop("auto_connect", None)  # son emplacement dans les premières versions
            return cfg
        except (OSError, json.JSONDecodeError) as exc:
            log.error("config.json illisible (%s), valeurs par défaut utilisées", exc)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    save_config(cfg)
    return cfg


def save_config(cfg: dict) -> None:
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CONFIG_PATH)
