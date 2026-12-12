"""Dossier config/ : toute la personnalisation au même endroit, migration des anciennes installations."""

from pathlib import Path

from saumon_tts import paths, sounds, voices
from saumon_tts.paths import migrate_to_config_dir


def old_install(home: Path) -> Path:
    """Disposition des versions ≤ 0.2.0."""
    (home / "data" / "voices" / "saumon" / "styles" / "angry").mkdir(parents=True)
    (home / "data" / "voices" / "saumon" / "meta.json").write_text('{"name": "Saumon"}', encoding="utf-8")
    (home / "data" / "voices" / "saumon" / "sample_0.wav").write_bytes(b"RIFF....")
    (home / "data" / "voices" / "saumon" / "styles" / "angry" / "a.wav").write_bytes(b"colere")
    (home / "data" / "sounds" / "fart").mkdir(parents=True)
    (home / "data" / "sounds" / "fart" / "mon-pet.mp3").write_bytes(b"prout")
    (home / "data" / "models").mkdir(parents=True)
    (home / "data" / "models" / "model.pth").write_bytes(b"poids")
    (home / "config.json").write_text('{"tts": {"command": "!parle"}}', encoding="utf-8")
    return home


def test_all_user_files_live_in_config_dir():
    assert paths.CONFIG_PATH.parent == paths.CONFIG_DIR
    assert voices.VOICES_DIR.parent == paths.CONFIG_DIR
    assert sounds.USER_SOUNDS_DIR.parent == paths.CONFIG_DIR
    assert paths.MODELS_DIR.parent == paths.DATA_DIR  # le modèle reste hors de la sauvegarde


def test_old_install_is_moved_into_config(tmp_path):
    home = old_install(tmp_path)
    notes = migrate_to_config_dir(home)
    cfg = home / "config"
    assert (cfg / "config.json").read_text(encoding="utf-8") == '{"tts": {"command": "!parle"}}'
    assert (cfg / "voices" / "saumon" / "meta.json").read_text(encoding="utf-8") == '{"name": "Saumon"}'
    assert (cfg / "voices" / "saumon" / "sample_0.wav").read_bytes() == b"RIFF...."
    assert (cfg / "voices" / "saumon" / "styles" / "angry" / "a.wav").read_bytes() == b"colere"
    assert (cfg / "sounds" / "fart" / "mon-pet.mp3").read_bytes() == b"prout"
    assert not (home / "config.json").exists()
    assert not (home / "data" / "voices").exists() and not (home / "data" / "sounds").exists()
    assert (home / "data" / "models" / "model.pth").read_bytes() == b"poids"  # modèle non déplacé
    assert len(notes) == 3


def test_migration_twice_does_nothing(tmp_path):
    home = old_install(tmp_path)
    migrate_to_config_dir(home)
    assert migrate_to_config_dir(home) == []


def test_migration_merges_into_existing_empty_dirs(tmp_path):
    """config/voices/ peut déjà exister (vide) : les voix y sont quand même déplacées."""
    home = old_install(tmp_path)
    (home / "config" / "voices").mkdir(parents=True)
    (home / "config" / "sounds" / "fart").mkdir(parents=True)
    migrate_to_config_dir(home)
    assert (home / "config" / "voices" / "saumon" / "sample_0.wav").exists()
    assert (home / "config" / "sounds" / "fart" / "mon-pet.mp3").exists()
    assert not (home / "data" / "voices").exists()


def test_migration_never_overwrites(tmp_path):
    home = old_install(tmp_path)
    (home / "config" / "voices" / "saumon").mkdir(parents=True)
    (home / "config" / "voices" / "saumon" / "meta.json").write_text("NOUVEAU", encoding="utf-8")
    (home / "config" / "config.json").write_text("NOUVEAU", encoding="utf-8")
    notes = migrate_to_config_dir(home)
    # Les fichiers déjà présents dans config/ sont gardés...
    assert (home / "config" / "config.json").read_text(encoding="utf-8") == "NOUVEAU"
    assert (home / "config" / "voices" / "saumon" / "meta.json").read_text(encoding="utf-8") == "NOUVEAU"
    # ...et les anciens doublons restent à leur place, rien n'est perdu.
    assert (home / "config.json").read_text(encoding="utf-8") == '{"tts": {"command": "!parle"}}'
    assert (home / "data" / "voices" / "saumon" / "meta.json").read_text(encoding="utf-8") == '{"name": "Saumon"}'
    # Le reste est déplacé.
    assert (home / "config" / "voices" / "saumon" / "sample_0.wav").exists()
    assert not (home / "data" / "voices" / "saumon" / "sample_0.wav").exists()
    assert any("Doublon" in n for n in notes)


def test_fresh_install_has_nothing_to_migrate(tmp_path):
    assert migrate_to_config_dir(tmp_path) == []
