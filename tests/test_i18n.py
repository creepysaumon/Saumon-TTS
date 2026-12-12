"""Traductions de l'interface : catalogues complets, choix de la langue, droite à gauche."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from saumon_tts import i18n
from saumon_tts.commands import SAYS, CommandProcessor
from saumon_tts.twitch_chat import ChatMessage
from saumon_tts.voices import LANGUAGES

ROOT = Path(__file__).resolve().parent.parent
TRANSLATED = [c for c in i18n.UI_LANGUAGES if c != i18n.SOURCE_LANGUAGE]


def _source_strings():
    spec = importlib.util.spec_from_file_location("i18n_strings", ROOT / "scripts" / "i18n_strings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.source_strings()


def _fields(text):
    return sorted(re.findall(r"\{(\w*)\}", text))


@pytest.fixture(autouse=True)
def back_to_french():
    yield
    i18n.set_language("fr")


def test_ten_languages():
    assert list(i18n.UI_LANGUAGES) == ["fr", "en", "zh", "hi", "es", "ar", "bn", "pt", "id", "ur"]
    for code in TRANSLATED:
        assert (i18n.LOCALES_DIR / f"{code}.json").is_file()


@pytest.mark.parametrize("code", TRANSLATED)
def test_catalog_complete(code):
    """Chaque texte de l'interface est traduit, avec les mêmes {champs}."""
    catalog = i18n.load_catalog(code)
    strings = _source_strings()
    assert len(strings) > 150
    missing = [s for s in strings if s not in catalog]
    assert not missing, f"{code} : {len(missing)} textes manquants, ex. {missing[:3]}"
    for fr, translated in catalog.items():
        assert _fields(fr) == _fields(translated), (code, fr, translated)
        assert translated.strip()
    unused = set(catalog) - set(strings)
    assert not unused, f"{code} : textes qui n'existent plus dans le code : {sorted(unused)[:3]}"


@pytest.mark.parametrize("code", TRANSLATED)
def test_catalog_is_valid_json(code):
    data = json.loads((i18n.LOCALES_DIR / f"{code}.json").read_text(encoding="utf-8"))
    assert data["_language"] == code


def test_tr_translates_and_formats():
    assert i18n.tr("Nouvelle voix") == "Nouvelle voix"
    i18n.set_language("en")
    assert i18n.tr("Nouvelle voix") == "New voice"
    assert i18n.tr("Voix « {name} » prête", name="Saumon") == 'Voice "Saumon" ready'
    assert i18n.tr("Texte inconnu {x}", x=1) == "Texte inconnu 1"  # absent : reste en français
    i18n.set_language("es")
    assert i18n.tr("En attente : {count}", count=3) == "En espera: 3"


def test_tr_accepts_a_field_named_text():
    i18n.set_language("en")
    assert i18n.tr("En file ({voice}) {user} : {text}", voice="v", user="u", text="t") == "Queued (v) u: t"


@pytest.mark.parametrize("raw, code", [
    ("fr_FR", "fr"), ("en-US", "en"), ("zh_CN", "zh"), ("zh-Hans-CN", "zh"), ("hi_IN", "hi"),
    ("es_MX", "es"), ("ar_SA", "ar"), ("bn_BD", "bn"), ("pt_BR", "pt"), ("pt_PT", "pt"),
    ("id_ID", "id"), ("in_ID", "id"), ("ur_PK", "ur"), ("fr_CA.UTF-8", "fr"),
    ("de_DE", None), ("", None), (None, None),
])
def test_normalize(raw, code):
    assert i18n.normalize(raw) == code


def test_resolve(monkeypatch):
    monkeypatch.delenv("SAUMON_TTS_LANG", raising=False)
    assert i18n.resolve("ar") == "ar"
    monkeypatch.setattr(i18n, "system_language", lambda: "hi")
    assert i18n.resolve("auto") == "hi"
    monkeypatch.setenv("SAUMON_TTS_LANG", "pt")
    assert i18n.resolve("ar") == "pt"


def test_unsupported_system_language_falls_back_to_english(monkeypatch):
    for var in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.setenv(var, "de_DE.UTF-8")
    monkeypatch.setattr(i18n.locale, "getlocale", lambda: ("de_DE", "UTF-8"))
    from PySide6.QtCore import QLocale

    monkeypatch.setattr(QLocale, "system", staticmethod(lambda: QLocale("de_DE")))
    assert i18n.system_language() == "en"


def test_rtl():
    assert i18n.is_rtl("ar") and i18n.is_rtl("ur")
    assert not any(i18n.is_rtl(c) for c in ("fr", "en", "zh", "hi", "bn", "es", "pt", "id"))


def test_speech_language_for_ui_exists_in_model():
    for code in i18n.UI_LANGUAGES:
        assert i18n.SPEECH_LANGUAGE_FOR_UI[code] in LANGUAGES


def test_broken_catalog_falls_back_to_french(tmp_path, monkeypatch):
    (tmp_path / "en.json").write_text("{pas du json", encoding="utf-8")
    monkeypatch.setattr(i18n, "LOCALES_DIR", tmp_path)
    i18n.set_language("en")
    assert i18n.tr("Nouvelle voix") == "Nouvelle voix"


# ------------------------------------------------------------------ voix : « pseudo dit »
def test_says_in_the_voice_language():
    assert set(SAYS) == set(LANGUAGES)
    cfg = {"tts": {"command": "!tts", "default_voice": "Bob", "read_username": True,
                   "allow_voice_choice": True, "permission": "everyone"}}
    langs = {"Bob": "en", "Ana": "es"}
    proc = CommandProcessor(lambda: cfg, lambda: list(langs), langs.get)
    m = ChatMessage("marcel", "Marcel", "!tts hello", "chan", {})
    assert proc.process(m)[0].text == "Marcel says: hello"
    m = ChatMessage("lucia", "Lucia", "!tts ana: hola", "chan", {})
    assert proc.process(m)[0].text == "Lucia dice: hola"


def test_ignored_reason_translated():
    i18n.set_language("en")
    cfg = {"tts": {"command": "!tts", "ignored_users": ["bot"]}}
    proc = CommandProcessor(lambda: cfg, lambda: ["Bob"])
    req, reason = proc.process(ChatMessage("bot", "Bot", "!tts hi", "chan", {}))
    assert req is None and reason == "Bot is ignored"
