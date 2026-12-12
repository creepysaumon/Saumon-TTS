"""Emplacements des fichiers de l'application (tout reste dans le dossier du projet).

Toute la personnalisation de l'utilisateur est dans UN seul dossier, config/ :
    config/config.json   les réglages
    config/voices/       les voix (extraits, cache, extraits d'émotion)
    config/sounds/       les bruitages ajoutés par l'utilisateur
Pour sauvegarder ou transférer sa personnalisation, il suffit de copier config/.

data/ ne contient que ce qui se retélécharge ou se recrée tout seul : le modèle
(data/models/) et le journal (data/saumon-tts.log).

Les versions jusqu'à 0.2.0 rangeaient config.json à la racine et les voix et sons dans
data/ : ils sont déplacés automatiquement dans config/ au premier lancement
(migrate_to_config_dir), sans rien écraser ni supprimer.

La variable d'environnement SAUMON_TTS_HOME permet de placer config/ et data/
ailleurs (utilisé par les tests pour ne jamais toucher aux vraies données).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("SAUMON_TTS_HOME") or ROOT)

CONFIG_DIR = HOME / "config"
CONFIG_PATH = CONFIG_DIR / "config.json"
VOICES_DIR = CONFIG_DIR / "voices"
USER_SOUNDS_DIR = CONFIG_DIR / "sounds"

DATA_DIR = HOME / "data"
MODELS_DIR = DATA_DIR / "models"
LOG_PATH = DATA_DIR / "saumon-tts.log"

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

# Messages de la migration, écrits dans le journal au démarrage (le journal n'existe
# pas encore au moment de l'import).
MIGRATION_LOG: list[str] = []


def _merge_move(src: Path, dst: Path, notes: list[str]) -> bool:
    """Déplace src vers dst sans jamais rien écraser.

    En cas de doublon (même nom des deux côtés), l'ancien reste en place et False est
    renvoyé. Les dossiers sont fusionnés élément par élément.
    """
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return True
    if src.is_dir() and dst.is_dir():
        ok = all([_merge_move(child, dst / child.name, notes) for child in list(src.iterdir())])
        if ok:
            try:
                src.rmdir()
            except OSError:
                pass
        return ok
    notes.append(f"Doublon laissé en place, rien n'est écrasé : {src}")
    return False


def migrate_to_config_dir(home: Path = HOME) -> list[str]:
    """Range l'ancienne disposition (≤ 0.2.0) dans config/. Sans effet si c'est déjà fait."""
    home = Path(home)
    config_dir = home / "config"
    notes: list[str] = []
    moves = [
        (home / "config.json", config_dir / "config.json"),
        (home / "data" / "voices", config_dir / "voices"),
        (home / "data" / "sounds", config_dir / "sounds"),
    ]
    for src, dst in moves:
        if not src.exists():
            continue
        try:
            if _merge_move(src, dst, notes):
                notes.append(f"Déplacé dans config/ : {src.relative_to(home).as_posix()}")
        except OSError as exc:  # fichier ouvert ailleurs, droits... : nouvel essai au prochain lancement
            notes.append(f"Impossible de déplacer {src} ({exc}) : nouvel essai au prochain lancement")
    return notes


try:
    MIGRATION_LOG.extend(migrate_to_config_dir(HOME))
except Exception as _exc:  # ne jamais empêcher le lancement
    MIGRATION_LOG.append(f"Migration vers config/ impossible : {_exc}")

for _d in (CONFIG_DIR, VOICES_DIR, USER_SOUNDS_DIR, DATA_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
