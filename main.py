"""Point d'entrée : python main.py"""

import os
import sys

# Avec pythonw.exe (sans console), stdout/stderr valent None : certaines
# bibliothèques (barres de progression...) planteraient en écrivant dedans.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from saumon_tts.gui import run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run())
