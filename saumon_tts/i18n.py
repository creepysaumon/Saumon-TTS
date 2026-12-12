"""Traductions de l'interface.

Les textes sont écrits en français dans le code et passent par ``tr()`` :
``tr("Nouvelle voix")`` ou ``tr("Voix « {name} » prête", name=nom)``.
Chaque langue a un fichier ``locales/<code>.json`` qui associe le texte français
à sa traduction. Un texte absent d'un fichier reste en français.

La langue se règle dans Paramètres. Par défaut (« auto »), on prend celle du
système si elle est disponible, sinon l'anglais. La variable d'environnement
SAUMON_TTS_LANG force une langue (utile pour les tests).
"""

from __future__ import annotations

import json
import locale
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

LOCALES_DIR = Path(__file__).resolve().parent / "locales"

# Nom de chaque langue écrit dans cette langue, pour que chacun retrouve la sienne.
UI_LANGUAGES: dict[str, str] = {
    "fr": "Français",
    "en": "English",
    "zh": "中文（简体）",
    "hi": "हिन्दी",
    "es": "Español",
    "ar": "العربية",
    "bn": "বাংলা",
    "pt": "Português",
    "id": "Bahasa Indonesia",
    "ur": "اردو",
}
RTL_LANGUAGES = {"ar", "ur"}
SOURCE_LANGUAGE = "fr"
FALLBACK_LANGUAGE = "en"  # système dans une langue non disponible

# Langue parlée par défaut proposée pour une nouvelle voix, selon la langue de
# l'interface. Le modèle ne parle ni bengali, ni indonésien, ni ourdou : on propose
# l'anglais, le malais (très proche de l'indonésien) et le hindi (proche de l'ourdou parlé).
SPEECH_LANGUAGE_FOR_UI = {
    "fr": "fr", "en": "en", "zh": "zh", "hi": "hi", "es": "es",
    "ar": "ar", "pt": "pt", "ur": "hi", "bn": "en", "id": "ms",
}

_current = SOURCE_LANGUAGE
_catalog: dict[str, str] = {}


def normalize(code: str | None) -> str | None:
    """'pt_BR' -> 'pt', 'zh-Hans-CN' -> 'zh', 'in' -> 'id'... None si non disponible."""
    if not code:
        return None
    code = code.replace("-", "_").split(".")[0].split("@")[0].lower()
    base = code.split("_")[0]
    if base == "in":  # ancien code de l'indonésien (Java/Android)
        base = "id"
    return base if base in UI_LANGUAGES else None


def system_language() -> str:
    """Langue du système si elle est disponible, sinon l'anglais."""
    candidates: list[str] = []
    try:
        from PySide6.QtCore import QLocale

        candidates += list(QLocale.system().uiLanguages()) + [QLocale.system().name()]
    except Exception:
        pass
    for var in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        candidates += os.environ.get(var, "").split(":")
    try:
        candidates.append(locale.getlocale()[0] or "")
    except Exception:
        pass
    for c in candidates:
        code = normalize(c)
        if code:
            return code
    return FALLBACK_LANGUAGE


def resolve(setting: str | None) -> str:
    """Langue à utiliser pour un réglage ('auto' ou un code)."""
    forced = normalize(os.environ.get("SAUMON_TTS_LANG"))
    if forced:
        return forced
    return normalize(setting) or system_language()


def load_catalog(code: str) -> dict[str, str]:
    if code == SOURCE_LANGUAGE:
        return {}
    path = LOCALES_DIR / f"{code}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.error("Traduction %s illisible (%s) : textes en français", code, exc)
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str) and v and not k.startswith("_")}


def set_language(code: str) -> str:
    global _current, _catalog
    code = normalize(code) or SOURCE_LANGUAGE
    _catalog = load_catalog(code)
    _current = code
    return code


def current_language() -> str:
    return _current


def is_rtl(code: str | None = None) -> bool:
    return (code or _current) in RTL_LANGUAGES


def tr(source: str, /, **kwargs) -> str:
    """Traduit un texte français ; les {champs} sont remplis avec kwargs."""
    out = _catalog.get(source, source)
    if kwargs:
        try:
            return out.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return source.format(**kwargs)
    return out
