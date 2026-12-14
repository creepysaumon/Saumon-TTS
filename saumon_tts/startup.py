"""Échec au lancement : une fenêtre lisible et une trace dans le journal.

L'application tourne sans console (pythonw) : sans cela, une erreur au démarrage ne montre rien.
Ce module n'utilise que la bibliothèque standard tant que possible : c'est peut-être une
dépendance qui manque.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback
from pathlib import Path


def _write_log(exc: BaseException) -> Path | None:
    """Ajoute l'erreur au journal (ou dans le dossier temporaire si data/ est inaccessible)."""
    text = (time.strftime("%Y-%m-%d %H:%M:%S") + " ERROR Lancement impossible\n"
            + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    candidates = []
    try:
        from .paths import LOG_PATH

        candidates.append(LOG_PATH)
    except Exception:
        pass
    candidates.append(Path(tempfile.gettempdir()) / "saumon-tts.log")
    for path in candidates:
        try:
            with open(path, "a", encoding="utf-8") as out:
                out.write(text)
            return path
        except OSError:
            continue
    return None


def _message(exc: BaseException, log_path: Path | None) -> str:
    from . import i18n
    from .i18n import tr

    if i18n.current_language() == i18n.SOURCE_LANGUAGE:  # langue pas encore choisie
        i18n.set_language(i18n.resolve("auto"))
    lines = [tr("Saumon-TTS n'a pas pu démarrer.")]
    if _repairable(exc):
        lines.append(tr("Un composant manque ou est bloqué (antivirus, installation interrompue). "
                        "Tes réglages et tes voix sont conservés."))
    elif isinstance(exc, ImportError):
        lines.append(tr("Un composant manque ou est bloqué (antivirus, installation interrompue) : relance "
                        "{script}, dans le dossier de l'application. Tes réglages et tes voix sont conservés.",
                        script="install.sh"))
    else:
        lines.append(tr("Redémarre le PC puis réessaie. Si le problème revient, signale-le en joignant le journal."))
    lines.append(tr("Détail : {error}", error=f"{type(exc).__name__}: {exc}"))
    if log_path:
        lines.append(tr("Journal : {path}", path=log_path))
    if _repairable(exc):
        lines.append(tr("Réparer l'installation maintenant ? Saumon-TTS se relancera tout seul."))
    return "\n\n".join(lines)


def _repairable(exc: BaseException) -> bool:
    return sys.platform == "win32" and isinstance(exc, ImportError)


def _show(text: str, question: bool = False) -> bool:
    """Affiche le message. Avec question : True si la réponse est oui (Windows seulement)."""
    if sys.platform == "win32":  # fenêtre de Windows : marche même si PySide6 est cassé
        import ctypes

        icon_error, foreground, yes_no, yes = 0x10, 0x10000, 0x4, 6
        flags = icon_error | foreground | (yes_no if question else 0)
        return ctypes.windll.user32.MessageBoxW(None, text, "Saumon-TTS", flags) == yes
    print(text, file=sys.stderr)
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication([])  # noqa: F841 (à garder en vie)
    QMessageBox.critical(None, "Saumon-TTS", text)
    return False


def report_failure(exc: BaseException) -> None:
    """Ne lève jamais d'erreur : c'est le dernier recours."""
    path = _write_log(exc)
    try:
        text = _message(exc, path)
    except Exception:
        text = f"Saumon-TTS n'a pas pu démarrer / could not start.\n\n{type(exc).__name__}: {exc}\n\n{path}"
    if os.environ.get("SAUMON_TTS_NO_DIALOG"):  # tests, lancement automatisé
        print(text, file=sys.stderr)
        return
    try:
        if _show(text, _repairable(exc)):
            from .windows_install import launch_repair

            launch_repair()
    except Exception as problem:
        print(text, file=sys.stderr)
        _write_log(problem)
