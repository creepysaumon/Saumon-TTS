"""Téléchargement des modèles et des programmes de voix.

Un seul mécanisme pour tous : fichiers publics, version figée, empreinte SHA-256 vérifiée, reprise
là où une coupure s'est produite (même après la fermeture de l'appli), place sur le disque vérifiée
avant de commencer. Aucun jeton ni identifiant n'est envoyé.
"""

from __future__ import annotations

import hashlib
import http.client
import logging
import shutil
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .errors import explain
from .i18n import tr
from .paths import retry

log = logging.getLogger(__name__)

GB = 1e9
BLOCK = 1 << 20
MARGIN = 300_000_000          # place à laisser libre sur le disque, en plus du fichier
RETRY_WAITS = (2, 5, 10, 20)  # secondes entre deux reprises, si la connexion coupe en route
SHOWN_FROM = 5_000_000        # pas d'avancement pour les petits fichiers

# Appelé pendant un gros téléchargement : (pour cent, taille totale en octets), puis (None, 0) à la fin.
on_progress = None


class DownloadError(RuntimeError):
    """Fichier impossible à obtenir (connexion, site, place sur le disque...)."""


@dataclass(frozen=True)
class File:
    name: str
    size: int
    sha256: str


def huggingface_url(repo: str, revision: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/"


def _tell(percent, total: int) -> None:
    if on_progress:
        try:
            on_progress(percent, total)
        except Exception:  # fenêtre fermée : le téléchargement continue
            log.debug("avancement perdu", exc_info=True)


def part_path(dest: Path, sha256: str) -> Path:
    """Morceau déjà reçu. L'empreinte dans le nom évite de compléter le fichier d'une autre version."""
    return dest.with_name(f"{dest.name}.{sha256[:8]}.part")


def _size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def check_space(folder: Path, needed: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if needed > 0 and free < needed + MARGIN:
        raise DownloadError(tr("Pas assez de place sur le disque : il faut {needed} Go libres, il en reste {free}.",
                               needed=f"{(needed + MARGIN) / GB:.1f}", free=f"{free / GB:.1f}"))


def _context() -> ssl.SSLContext:
    try:  # certificats de certifi : fiables avec un Python portable
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _digest(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _receive(url: str, part: Path, size: int) -> None:
    """Complète `part`. Lève OSError ou HTTPException si la connexion coupe ; ce qui est reçu reste."""
    done = _size(part)
    if size and done >= size:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, timeout=60, context=_context()) as src:
        resumed = getattr(src, "status", None) == 206
        if not resumed:
            done = 0  # le site ne sait pas reprendre
        total = size or done + int(src.headers.get("Content-Length") or 0)
        shown = None
        with open(part, "ab" if resumed else "wb") as dst:
            while block := src.read(BLOCK):
                dst.write(block)
                done += len(block)
                percent = min(99, 100 * done // total) if total else 0
                if total >= SHOWN_FROM and percent != shown:
                    _tell(shown := percent, total)
    if total and done < total:
        raise ConnectionError("connexion coupée")


def fetch(url: str, dest: Path, sha256: str, size: int = 0) -> None:
    """Télécharge un fichier, en reprenant un essai précédent. Un fichier dont l'empreinte n'est
    pas la bonne est effacé."""
    part, attempt = part_path(dest, sha256), 0
    try:
        check_space(dest.parent, size - _size(part))
        while True:
            before = _size(part)
            try:
                _receive(url, part, size)
            except urllib.error.HTTPError as exc:
                if exc.code != 416 or not before:  # 416 : le morceau gardé est plus long que le fichier
                    raise
                part.unlink()
                continue
            except (OSError, http.client.HTTPException) as exc:
                got = _size(part)
                if got <= before and not attempt:
                    raise  # rien reçu du tout : pas de connexion, inutile d'attendre
                attempt = 1 if got > before else attempt + 1
                if attempt > len(RETRY_WAITS):
                    raise
                log.warning("Téléchargement de %s coupé à %d Mo (%s), reprise.", dest.name, got // 1_000_000, exc)
                time.sleep(RETRY_WAITS[attempt - 1])
                continue
            if _digest(part) == sha256:
                retry(lambda: part.replace(dest))
                for old in dest.parent.glob(dest.name + ".*part"):  # essais d'autres versions
                    old.unlink(missing_ok=True)
                return
            part.unlink()
            if not before:
                raise ValueError(tr("fichier incomplet ou modifié"))
            # Reprise d'un vieux morceau qui n'allait pas avec la suite : on recommence de zéro.
    except DownloadError:
        raise
    except Exception as exc:
        raise DownloadError(tr("Téléchargement du modèle impossible.") + f"\n{dest.name} : {explain(exc)}") from exc
    finally:
        _tell(None, 0)


def fetch_all(base_url: str, files, folder: Path) -> None:
    """Télécharge les fichiers absents du dossier."""
    missing = [f for f in files if not (folder / f.name).exists()]
    check_space(folder, sum(f.size - _size(part_path(folder / f.name, f.sha256)) for f in missing))
    for f in missing:
        log.info("Téléchargement de %s (%.0f Mo)...", f.name, f.size / 1e6)
        fetch(base_url + f.name, folder / f.name, f.sha256, f.size)
    # Restes d'un téléchargement interrompu des versions précédentes.
    for old in (folder / ".cache").rglob("*.incomplete"):
        old.unlink(missing_ok=True)
