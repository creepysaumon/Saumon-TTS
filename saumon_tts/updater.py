"""Mise à jour de Saumon-TTS vers la dernière release GitHub.

Seul le code de l'application est remplacé (saumon_tts/, main.py, scripts...).
Ne sont jamais touchés : config/ (réglages, voix, sons), data/ (modèle, journal),
l'ancien config.json des versions ≤ 0.2.0, le Python
embarqué (python/) et les raccourcis créés par l'installation.

Si les dépendances ont changé (requirements.txt ou install_recipe), il faut refaire
l'installation après la mise à jour (windows_install.py ou install.sh) : apply_update le
signale (UpdateResult.needs_install), et data/installation-a-finir le rappelle tant
que ce n'est pas fait.

En ligne de commande (utilisé par upgrade.sh) :
    python -m saumon_tts.updater          vérifie, télécharge et installe
    python -m saumon_tts.updater --check  vérifie seulement
Codes de sortie : 0 rien à faire ou mise à jour faite, 10 mise à jour faite et
install à relancer, 1 erreur.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import ssl
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import __version__, pending
from .errors import explain
from .i18n import tr

log = logging.getLogger(__name__)

REPO = "creepysaumon/Saumon-TTS"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
APP_ROOT = Path(__file__).resolve().parent.parent

# Jamais écrits ni supprimés par la mise à jour (noms au premier niveau du dossier).
PROTECTED = {
    "config", "data", "config.json", "python", pending.STAGE_DIR, ".git", ".venv", "venv",
    ".installation", "Saumon-TTS.lnk", "Saumon-TTS (diagnostic).lnk", "Saumon-TTS.app", "Saumon-TTS.desktop",
}
# Dossiers entièrement fournis par la release : les fichiers qui n'y sont plus sont supprimés.
MANAGED_DIRS = ("saumon_tts", "scripts")
EXIT_NEEDS_INSTALL = 10


class UpdateError(Exception):
    """Erreur lisible par l'utilisateur."""


@dataclass
class ReleaseInfo:
    version: str          # "0.1.2"
    tag: str              # "v0.1.2"
    page_url: str
    asset_name: str
    asset_url: str
    sums_url: str | None  # SHA256SUMS.txt
    notes: str = ""


@dataclass
class UpdateResult:
    old_version: str
    new_version: str
    needs_install: bool   # requirements.txt ou install_recipe modifié


# --------------------------------------------------------------------------- versions
def parse_version(text: str) -> tuple[int, ...]:
    m = re.match(r"^v?(\d+(?:\.\d+)*)", text.strip())
    if not m:
        raise ValueError(f"version illisible : {text!r}")
    return tuple(int(x) for x in m.group(1).split("."))


def is_newer(candidate: str, current: str = __version__) -> bool:
    a, b = parse_version(candidate), parse_version(current)
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def asset_suffix(platform: str = sys.platform) -> str:
    return "-windows.zip" if platform == "win32" else "-macos-linux.tar.gz"


def install_recipe(platform: str = sys.platform) -> str:
    """Fichier qui fixe Python et PyTorch : s'il change, l'installation est à refaire."""
    return "saumon_tts/windows_recipe.py" if platform == "win32" else "install.sh"


def is_dev_checkout(root: Path = APP_ROOT) -> bool:
    """Dossier cloné avec git : la mise à jour se fait avec git pull, pas ici."""
    return (root / ".git").exists()


# --------------------------------------------------------------------------- réseau
def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _open(url: str, timeout: float = 30):
    req = urllib.request.Request(url, headers={
        "User-Agent": f"Saumon-TTS/{__version__}",
        "Accept": "application/vnd.github+json" if "api.github.com" in url else "*/*",
    })
    return urllib.request.urlopen(req, timeout=timeout, context=_ssl_context())


def release_from_json(data: dict, platform: str = sys.platform) -> ReleaseInfo:
    tag = data.get("tag_name") or ""
    version = ".".join(str(x) for x in parse_version(tag))
    assets = {a.get("name", ""): a.get("browser_download_url", "") for a in data.get("assets", [])}
    suffix = asset_suffix(platform)
    name = next((n for n in assets if n.endswith(suffix)), None)
    if not name:
        raise UpdateError(tr("La version {tag} n'a pas de paquet pour ce système ({suffix}).", tag=tag, suffix=suffix))
    return ReleaseInfo(
        version=version, tag=tag, page_url=data.get("html_url") or RELEASES_PAGE,
        asset_name=name, asset_url=assets[name], sums_url=assets.get("SHA256SUMS.txt"),
        notes=data.get("body") or "",
    )


def fetch_latest_release(platform: str = sys.platform) -> ReleaseInfo:
    try:
        with _open(API_LATEST) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise UpdateError(tr("Impossible de joindre GitHub ({error}).", error=explain(exc))) from exc
    return release_from_json(data, platform)


def check_for_update(current: str = __version__) -> ReleaseInfo | None:
    """La dernière release si elle est plus récente que la version installée."""
    info = fetch_latest_release()
    return info if is_newer(info.version, current) else None


def download(url: str, dest: Path, progress: Callable[[int, int], None] | None = None) -> Path:
    try:
        with _open(url, timeout=60) as resp, open(dest, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(256 * 1024):
                out.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    except Exception as exc:
        raise UpdateError(tr("Téléchargement impossible ({error}).", error=explain(exc))) from exc
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def expected_hash(sums_text: str, name: str) -> str | None:
    for line in sums_text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name:
            return parts[0].lower()
    return None


# --------------------------------------------------------------------------- installation
def _safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                target = (dest / member).resolve()
                if dest not in target.parents and target != dest:
                    raise UpdateError(tr("Archive invalide (chemin suspect : {path}).", path=member))
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            if hasattr(tarfile, "data_filter"):
                t.extractall(dest, filter="data")
            else:  # Python sans filtre : vérification à la main
                for m in t.getmembers():
                    target = (dest / m.name).resolve()
                    if (dest not in target.parents and target != dest) or m.issym() or m.islnk():
                        raise UpdateError(tr("Archive invalide (chemin suspect : {path}).", path=m.name))
                t.extractall(dest)


def _find_app_dir(extracted: Path) -> Path:
    for candidate in [extracted, *sorted(p for p in extracted.iterdir() if p.is_dir())]:
        if (candidate / "main.py").is_file() and (candidate / "saumon_tts" / "__init__.py").is_file():
            return candidate
    raise UpdateError(tr("Archive invalide : Saumon-TTS introuvable dedans."))


def read_version(app_dir: Path) -> str:
    text = (app_dir / "saumon_tts" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__ = "([^"]+)"', text, re.M)
    if not m:
        raise UpdateError(tr("Archive invalide : version introuvable."))
    return m.group(1)


def _file_digest(path: Path) -> str | None:
    """Empreinte du contenu, sans tenir compte des fins de ligne (CRLF / LF)."""
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def apply_update(archive: Path, root: Path = APP_ROOT, platform: str = sys.platform) -> UpdateResult:
    """Installe le contenu de l'archive dans root, sans toucher aux données (étapes : voir pending.py)."""
    root = Path(root)
    pending.finish(root)  # reste d'une mise à jour coupée
    old_version = read_version(root) if (root / "saumon_tts" / "__init__.py").is_file() else "?"
    deps = ("requirements.txt", "requirements-modele.txt", install_recipe(platform))

    with tempfile.TemporaryDirectory(prefix="saumon-maj-") as tmp:
        tmp = Path(tmp)
        _safe_extract(archive, tmp)
        new = _find_app_dir(tmp)
        new_version = read_version(new)

        files = sorted(
            rel.as_posix() for p in new.rglob("*") if p.is_file()
            and "__pycache__" not in (rel := p.relative_to(new)).parts and rel.parts[0] not in PROTECTED)
        kept = set(files)
        # Fichiers de code qui n'existent plus dans la nouvelle version
        obsolete = sorted(
            rel for d in MANAGED_DIRS if (root / d).is_dir() and (new / d).is_dir()
            for p in (root / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts
            and (rel := p.relative_to(root).as_posix()) not in kept)
        needs_install = pending.install_pending(root) or any(
            (new / name).is_file() and _file_digest(root / name) != _file_digest(new / name) for name in deps)
        try:
            pending.stage(new, root, files, obsolete, needs_install)
        except OSError as exc:  # disque plein, dossier protégé : l'application n'a pas changé
            shutil.rmtree(root / pending.STAGE_DIR, ignore_errors=True)
            raise UpdateError(tr("Mise à jour non installée, rien n'a été modifié ({error}).", error=explain(exc))) from exc
    try:
        pending.finish(root)
    except OSError as exc:
        raise UpdateError(tr("Un fichier de l'application est bloqué ({error}). Ferme Saumon-TTS puis relance-le : "
                             "la mise à jour se terminera toute seule.", error=explain(exc))) from exc
    return UpdateResult(old_version, new_version, needs_install)


def download_and_apply(info: ReleaseInfo, root: Path = APP_ROOT,
                       progress: Callable[[int, int], None] | None = None) -> UpdateResult:
    if is_dev_checkout(root):
        raise UpdateError(tr("Ce dossier est un clone git : mets-le à jour avec « git pull »."))
    with tempfile.TemporaryDirectory(prefix="saumon-dl-") as tmp:
        want = None
        if info.sums_url:
            sums = download(info.sums_url, Path(tmp) / "SHA256SUMS.txt").read_text(encoding="utf-8")
            want = expected_hash(sums, info.asset_name)
        if not want:
            raise UpdateError(tr("Cette version ne peut pas être vérifiée (empreinte SHA-256 absente) : elle n'est "
                                 "pas installée. Réessaie plus tard."))
        archive = download(info.asset_url, Path(tmp) / info.asset_name, progress)
        if want != sha256(archive):
            raise UpdateError(tr("Le fichier téléchargé est corrompu (empreinte SHA-256 différente)."))
        return apply_update(archive, root)


# --------------------------------------------------------------------------- ligne de commande
def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    print(f"Saumon-TTS : version installée {__version__}")
    try:
        if is_dev_checkout():
            print("Ce dossier est un clone git : mets-le à jour avec « git pull ».")
            return 1
        if pending.finish(APP_ROOT):
            print(f"La mise à jour interrompue est maintenant terminée : version {read_version(APP_ROOT)}.")
            return EXIT_NEEDS_INSTALL if pending.install_pending(APP_ROOT) else 0
        print("Recherche de la dernière version sur GitHub...")
        info = check_for_update()
        if info is None:
            print("Tu as déjà la dernière version.")
            if pending.install_pending(APP_ROOT) and "--check" not in argv:
                print("Son installation n'est pas terminée : elle va être relancée.")
                return EXIT_NEEDS_INSTALL
            return 0
        print(f"Nouvelle version disponible : {info.version} ({info.page_url})")
        if "--check" in argv:
            return 0

        last = [-1]

        def progress(done, total):
            pct = done * 100 // total if total else 0
            if pct // 10 != last[0]:
                last[0] = pct // 10
                print(f"  téléchargement... {pct} %", flush=True)

        result = download_and_apply(info, progress=progress)
    except (UpdateError, OSError) as exc:
        print(f"*** Mise à jour impossible : {exc}")
        return 1
    print(f"Mise à jour terminée : {result.old_version} -> {result.new_version}.")
    print("Tes réglages, tes voix et le modèle sont conservés.")
    if result.needs_install:
        print("Les dépendances ont changé : l'installation va être relancée.")
        return EXIT_NEEDS_INSTALL
    return 0


if __name__ == "__main__":
    sys.exit(main())
