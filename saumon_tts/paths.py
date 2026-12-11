"""Emplacements des fichiers de l'application (tout reste dans le dossier du projet).

La variable d'environnement SAUMON_TTS_HOME permet de placer config.json et data/
ailleurs (utilisé par les tests pour ne jamais toucher aux vraies données).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("SAUMON_TTS_HOME") or ROOT)
DATA_DIR = HOME / "data"
VOICES_DIR = DATA_DIR / "voices"
MODELS_DIR = DATA_DIR / "models"
CONFIG_PATH = HOME / "config.json"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

for _d in (DATA_DIR, VOICES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
