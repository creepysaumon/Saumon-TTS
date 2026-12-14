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


def finish_update() -> None:
    """Termine une mise à jour coupée en route, avant de charger le reste de l'application."""
    from saumon_tts import pending

    if pending.finish(os.path.dirname(os.path.abspath(__file__))):
        # La version précédente de ces modules est déjà en mémoire : on la relira.
        for name in [m for m in sys.modules if m.split(".")[0] == "saumon_tts"]:
            del sys.modules[name]


def diagnostic() -> int:
    """Raccourci « diagnostic » : console ouverte, même si l'application s'arrête net."""
    import subprocess

    code = subprocess.call([sys.executable, "-X", "faulthandler", os.path.abspath(__file__)])
    input(f"\nSaumon-TTS : code {code}. [Entrée / Enter]")
    return code


def main() -> int:
    try:
        finish_update()
        from saumon_tts.gui import run

        return run()
    except Exception as exc:
        from saumon_tts.startup import report_failure

        report_failure(exc)
        return 1


if __name__ == "__main__":
    sys.exit(diagnostic() if "--diagnostic" in sys.argv[1:] else main())
