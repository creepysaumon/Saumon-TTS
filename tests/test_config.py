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


# --------------------------------------------------------------------------- fichier abîmé : rien n'est perdu
@pytest.fixture(autouse=True)
def no_notice():
    config_mod.NOTICES.clear()
    config_mod._not_backed_up = False
    yield
    config_mod.NOTICES.clear()
    config_mod._not_backed_up = False


def copies(path):
    return sorted(path.parent.glob("config.abime-*.json"))


@pytest.mark.parametrize("content", [b'{"twitch": {"channel": "mo', b"", b"[]", b'"texte"', b"\x00\xff\xfe\x81"])
def test_unreadable_file_is_kept_aside(cfg_path, content):
    cfg_path.write_bytes(content)
    assert load_config() == DEFAULT_CONFIG
    (kept,) = copies(cfg_path)
    assert kept.read_bytes() == content
    assert config_mod.NOTICES == [("unreadable", [], kept.name)]
    load_config()  # le nouveau fichier est sain : ni nouvelle copie, ni nouveau message
    assert len(copies(cfg_path)) == 1 and len(config_mod.NOTICES) == 1


def test_two_damaged_files_give_two_copies(cfg_path):
    for content in (b"{un", b"{deux"):
        cfg_path.write_bytes(content)
        load_config()
    assert sorted(p.read_bytes() for p in copies(cfg_path)) == [b"{deux", b"{un"]


def test_never_overwritten_while_it_cannot_be_copied(cfg_path, monkeypatch):
    cfg_path.write_bytes(b"{ abime")

    def locked(*args):
        raise PermissionError("fichier ouvert ailleurs")

    with monkeypatch.context() as m:
        m.setattr(config_mod.shutil, "copyfile", locked)
        cfg = load_config()
        save_config(cfg)
        assert cfg_path.read_bytes() == b"{ abime"
    save_config(cfg)  # la copie est redevenue possible
    assert copies(cfg_path)[0].read_bytes() == b"{ abime"
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == DEFAULT_CONFIG


def test_notepad_files_are_read(cfg_path, monkeypatch):
    text = '{"twitch": {"channel": "moi"}, "tts": {"command": "!parlé"}}'
    monkeypatch.setattr(config_mod.locale, "getpreferredencoding", lambda *a: "cp1252")
    for encoding in ("utf-8-sig", "cp1252"):
        cfg_path.write_bytes(text.encode(encoding))
        cfg = load_config()
        assert cfg["twitch"]["channel"] == "moi" and cfg["tts"]["command"] == "!parlé"
    assert not copies(cfg_path) and not config_mod.NOTICES


@pytest.mark.parametrize("section, name, value", [
    ("tts", "max_chars", "deux cents"), ("tts", "max_chars", None), ("tts", "max_queue", -1),
    ("tts", "permission", "abonnes"), ("tts", "ignored_users", "nightbot"), ("tts", "banned_words", [None]),
    ("tts", "allow_styles", "oui"), ("tts", "command", None),
    ("audio", "volume", None), ("audio", "volume", float("nan")), ("audio", "speed", 0),
    ("audio", "output_device", 1.5), ("twitch", "channel", {"nom": "moi"}), ("ui", "language", 3.0e999),
    ("updates", "check_on_start", 1),
])
def test_invalid_value_alone_is_reset(cfg_path, section, name, value):
    data = {"kick": {"channel": "gardee"}, section: {name: value}}
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    cfg = load_config()
    if name != "language":  # un nombre reste un texte, sans danger : langue du système
        assert cfg[section][name] == DEFAULT_CONFIG[section][name]
        (notice,) = config_mod.NOTICES
        assert notice[:2] == ("values", [f"{section}.{name}"])
        assert json.loads(copies(cfg_path)[0].read_text(encoding="utf-8")).keys() == data.keys()
    assert cfg["kick"]["channel"] == "gardee"
    config_mod.NOTICES.clear()
    load_config()
    assert not config_mod.NOTICES  # réparé dans le fichier aussi


@pytest.mark.parametrize("section", ["ui", "tts", "chat", "twitch", "updates"])
def test_invalid_section_is_reset(cfg_path, section):
    cfg_path.write_text(json.dumps({section: None, "kick": {"channel": "gardee"}}), encoding="utf-8")
    cfg = load_config()
    assert cfg[section] == DEFAULT_CONFIG[section] and cfg["kick"]["channel"] == "gardee"


def test_usable_values_are_untouched(cfg_path):
    """Réglages écrits à la main que les versions précédentes acceptaient, et réglages inconnus."""
    data = {"tts": {"max_chars": "350", "max_queue": 500.0, "futur": [1]}, "audio": {"output_device": "Casque"},
            "twitch": {"channel": 12345}, "nouveau": {"x": 1}}
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    cfg = load_config()
    assert cfg["tts"]["max_chars"] == 350 and cfg["tts"]["max_queue"] == 500
    assert cfg["tts"]["futur"] == [1] and cfg["nouveau"] == {"x": 1}
    assert cfg["audio"]["output_device"] == "Casque" and cfg["twitch"]["channel"] == "12345"
    assert not config_mod.NOTICES and not copies(cfg_path)


def test_power_cut_while_saving_keeps_the_old_file(cfg_path, monkeypatch):
    save_config(DEFAULT_CONFIG)
    before = cfg_path.read_bytes()

    def cut(*args):
        raise OSError("coupure")

    monkeypatch.setattr("saumon_tts.paths.os.fsync", cut)
    with pytest.raises(OSError):
        save_config({"tts": {}})
    assert cfg_path.read_bytes() == before
