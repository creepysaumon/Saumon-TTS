"""Lecture et écriture de config.json."""

import json

import pytest

from saumon_tts import config as config_mod
from saumon_tts.config import DEFAULT_CONFIG, load_config, save_config


@pytest.fixture
def cfg_path(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(config_mod, "CONFIG_PATH", path)
    return path


def test_created_with_defaults(cfg_path):
    cfg = load_config()
    assert cfg == DEFAULT_CONFIG
    assert cfg is not DEFAULT_CONFIG
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == DEFAULT_CONFIG


def test_defaults_not_mutated(cfg_path):
    cfg = load_config()
    cfg["tts"]["ignored_users"].append("x")
    assert "x" not in DEFAULT_CONFIG["tts"]["ignored_users"]


def test_round_trip_unicode(cfg_path):
    cfg = load_config()
    cfg["tts"]["command"] = "!parlé"
    cfg["tts"]["banned_words"] = ["élève", "ça"]
    save_config(cfg)
    assert load_config()["tts"]["banned_words"] == ["élève", "ça"]
    assert "élève" in cfg_path.read_text(encoding="utf-8")  # lisible à la main


def test_partial_file_is_completed(cfg_path):
    cfg_path.write_text(json.dumps({"twitch": {"channel": "moi"}, "tts": {"command": "!dis"}}), encoding="utf-8")
    cfg = load_config()
    assert cfg["twitch"]["channel"] == "moi"
    assert cfg["tts"]["command"] == "!dis"
    assert cfg["tts"]["max_chars"] == DEFAULT_CONFIG["tts"]["max_chars"]
    assert cfg["audio"] == DEFAULT_CONFIG["audio"]


def test_corrupted_file_falls_back(cfg_path):
    cfg_path.write_text("{ pas du json", encoding="utf-8")
    assert load_config() == DEFAULT_CONFIG


def test_no_credentials_in_config():
    flat = json.dumps(DEFAULT_CONFIG).lower()
    for word in ("token", "password", "oauth", "secret"):
        assert word not in flat


def test_save_is_atomic(cfg_path):
    save_config(DEFAULT_CONFIG)
    assert not cfg_path.with_suffix(".json.tmp").exists()


@pytest.mark.parametrize("chat", [None, {}, {"auto_connect": False}, {"auto_connect": True}])
def test_auto_connect_enabled_once_for_existing_users(cfg_path, chat):
    data = {"twitch": {"channel": "moi"}}
    if chat is not None:
        data["chat"] = chat
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    cfg = load_config()
    assert cfg["chat"]["auto_connect"] is True
    cfg["chat"]["auto_connect"] = False  # décoché par l'utilisateur : on n'y revient plus
    save_config(cfg)
    assert load_config()["chat"]["auto_connect"] is False


def test_old_auto_connect_moved_to_chat(cfg_path):
    cfg_path.write_text(json.dumps({"twitch": {"channel": "moi", "auto_connect": True}}), encoding="utf-8")
    cfg = load_config()
    assert cfg["chat"]["auto_connect"] is True
    assert "auto_connect" not in cfg["twitch"]
    assert cfg["kick"]["channel"] == cfg["youtube"]["channel"] == cfg["tiktok"]["channel"] == ""
