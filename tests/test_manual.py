"""Manuel des commandes à copier dans le bot du streamer (500 caractères max)."""

import copy

import pytest

from saumon_tts import i18n
from saumon_tts.config import DEFAULT_CONFIG
from saumon_tts.manual import MAX_CHARS, build_manual

VOICES = ["Saumon", "Bob l'Éponge", "Truite"]


@pytest.fixture(autouse=True)
def back_to_french():
    yield
    i18n.set_language("fr")


@pytest.fixture
def cfg():
    return copy.deepcopy(DEFAULT_CONFIG)


def test_manual_contents(cfg):
    text = build_manual(cfg, VOICES)
    assert len(text) <= MAX_CHARS and "\n" not in text
    for needle in ("!tts ton message", "!tts saumon:", "(angry)", "(asmr)", "(echo)", "(fart)",
                   "(normal)", "(vox:saumon)", "(lang:en)", "!ttsskip", "Bob l'Éponge"):
        assert needle in text


def test_manual_follows_settings(cfg):
    cfg["tts"]["command"] = "!parle"
    cfg["tts"]["allow_styles"] = False
    cfg["tts"]["allow_voice_choice"] = False
    cfg["tts"]["skip_command"] = ""
    text = build_manual(cfg, VOICES)
    assert "!parle" in text and "!tts" not in text
    assert "(angry)" not in text and "(vox:" not in text and "Saumon" not in text


def test_manual_without_voice_choice_keeps_lang(cfg):
    cfg["tts"]["allow_voice_choice"] = False
    text = build_manual(cfg, VOICES)
    assert "(lang:en)" in text and "(vox:" not in text


@pytest.mark.parametrize("lang", list(i18n.UI_LANGUAGES))
def test_manual_fits_in_every_language(cfg, lang):
    i18n.set_language(lang)
    many = [f"Voix numéro {i} avec un nom long" for i in range(30)]
    for voices in ([], VOICES, many):
        text = build_manual(cfg, voices)
        assert 0 < len(text) <= MAX_CHARS
        assert "(fart)" in text and "(normal)" in text  # l'essentiel reste


def test_manual_drops_least_useful_parts_first(cfg):
    many = [f"Voix {i}" * 5 for i in range(40)]
    text = build_manual(cfg, many)
    assert "Voix 0" not in text  # la liste des voix part en premier
    assert "(angry)" in text and "!tts ton message" in text
    assert build_manual(cfg, VOICES, limit=40) == "TTS : !tts ton message"
    assert build_manual(cfg, VOICES, limit=10).endswith("…")
