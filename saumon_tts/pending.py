"""Mise à jour en deux temps : tout préparer à côté, puis mettre en place. Reprise après une coupure.

1. stage() copie la nouvelle version dans .maj-en-cours/, puis écrit pret.json. Avant ce fichier,
   rien n'a changé dans l'application : une coupure ne laisse qu'un dossier à jeter.
2. finish() déplace les fichiers à leur place, saumon_tts/__init__.py (la version) en dernier. Une
   coupure ici laisse un mélange de deux versions : main.py rappelle finish() avant tout le reste.

Si les dépendances ont changé, data/installation-a-finir existe jusqu'à ce que install.bat ou
install.sh arrive au bout.

Bibliothèque standard seulement, et aucun import du reste de l'application : ce module doit
marcher au milieu d'un mélange de versions.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

STAGE_DIR = ".maj-en-cours"
READY = "pret.json"
VERSION_FILE = "saumon_tts/__init__.py"
INSTALL_MARK = "data/installation-a-finir"


def _retry(action, attempts: int = 10):
    """Sous Windows, un antivirus peut tenir un fichier un court instant."""
    for left in reversed(range(attempts)):
        try:
            return action()
        except PermissionError:
            if not left:
                raise
            time.sleep(0.1)


def _remove(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def stage(new: Path, root: Path, files: list[str], obsolete: list[str], needs_install: bool) -> None:
    """Prépare la mise à jour : files (chemins relatifs, avec des « / ») sont copiés depuis new."""
    folder = root / STAGE_DIR
    _remove(folder)
    for rel in files:
        target = folder / "fichiers" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(new / rel, target)
        shutil.copymode(new / rel, target)
    data = {"files": files, "obsolete": obsolete, "needs_install": needs_install}
    tmp = folder / (READY + ".tmp")
    with open(tmp, "w", encoding="utf-8") as out:
        json.dump(data, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, folder / READY)


def finish(root: Path) -> bool:
    """Met en place une mise à jour préparée. Sans effet s'il n'y en a pas. Se relance sans risque.

    Retourne True si une mise à jour a été mise en place. Lève OSError si un fichier est bloqué :
    le prochain appel reprendra où celui-ci s'est arrêté.
    """
    root = Path(root)
    folder = root / STAGE_DIR
    if not folder.is_dir():
        return False
    try:
        data = json.loads((folder / READY).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):  # coupée pendant la préparation : l'application est intacte
        _remove(folder)
        return False
    if data["needs_install"]:
        mark = root / INSTALL_MARK
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text("Relance install.bat ou install.sh.\n", encoding="utf-8")
    for rel in sorted(data["files"], key=lambda f: f == VERSION_FILE):  # la version en dernier
        if rel == VERSION_FILE:
            _clean(root, data["obsolete"])
        source, target = folder / "fichiers" / rel, root / rel
        if source.is_file():  # sinon : déjà déplacé avant la coupure
            target.parent.mkdir(parents=True, exist_ok=True)
            _retry(lambda: os.replace(source, target))
    _retry(lambda: (folder / READY).unlink())
    _remove(folder)
    return True


def _clean(root: Path, obsolete: list[str]) -> None:
    """Fichiers qui n'existent plus dans la nouvelle version, et caches Python."""
    for rel in obsolete:
        _retry(lambda: (root / rel).unlink(missing_ok=True))
    for name in ("saumon_tts", "scripts"):
        for cache in [p for p in (root / name).rglob("__pycache__") if p.is_dir()]:
            _remove(cache)


def install_pending(root: Path) -> bool:
    """Les dépendances de cette version n'ont pas (encore) été installées."""
    return (Path(root) / INSTALL_MARK).is_file()
