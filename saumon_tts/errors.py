"""Erreurs de Windows, du réseau et de la carte son, dites simplement.

Le détail technique reste dans le journal : l'interface n'affiche que explain().
"""

from __future__ import annotations

import errno
import http.client
import re
import socket
import ssl
import urllib.error

from .i18n import tr

_NO_INTERNET = re.compile(r"getaddrinfo|name or service not known|nodename nor servname|name resolution|"
                          r"no address associated|network is unreachable|no route to host", re.IGNORECASE)
_NO_INTERNET_CODES = {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, 10050, 10051, 10065, 11001}
_TIMEOUT = re.compile(r"timed? ?out", re.IGNORECASE)


def _chain(exc: BaseException):
    """L'erreur et celles qui l'ont provoquée (urllib range la vraie dans `reason`)."""
    seen: list[BaseException] = []
    while isinstance(exc, BaseException) and exc not in seen:
        seen.append(exc)
        reason = getattr(exc, "reason", None)
        exc = reason if isinstance(reason, BaseException) else exc.__cause__
    return seen


def _known(exc: BaseException) -> str | None:
    text, code = str(exc), getattr(exc, "winerror", None) or getattr(exc, "errno", None)
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (404, 410):
            return tr("le fichier n'est plus sur le site")
        return tr("le site refuse ou est en panne (code {code}), réessaie plus tard", code=exc.code)
    if isinstance(exc, ssl.SSLCertVerificationError):
        return tr("connexion sécurisée refusée : vérifie la date et l'heure de l'ordinateur, ou ton antivirus")
    if isinstance(exc, socket.gaierror) or (
            isinstance(exc, OSError) and (code in _NO_INTERNET_CODES or _NO_INTERNET.search(text))):
        return tr("pas de connexion internet, ou site injoignable")
    if isinstance(exc, TimeoutError) or (isinstance(exc, OSError) and _TIMEOUT.search(text)):
        return tr("le site ne répond pas, réessaie plus tard")
    if isinstance(exc, (ConnectionError, ssl.SSLError, http.client.HTTPException)):
        return tr("la connexion a été coupée, réessaie")
    if isinstance(exc, OSError) and code in (errno.ENOSPC, 112, 39):
        return tr("le disque est plein")
    if isinstance(exc, PermissionError):
        return tr("fichier ouvert dans un autre programme, ou bloqué par l'antivirus : {path}",
                  path=exc.filename or "?")
    if isinstance(exc, FileNotFoundError):
        return tr("fichier introuvable : {path}", path=exc.filename or "?")
    if isinstance(exc, MemoryError) or "out of memory" in text.lower():
        return tr("plus assez de mémoire : ferme un jeu ou un autre programme")
    return None


def explain(exc: BaseException) -> str:
    """Phrase simple pour l'interface. Une erreur inconnue, ou déjà écrite par l'appli, reste telle quelle."""
    kind = type(exc).__name__
    if kind == "PortAudioError":
        return tr("la sortie audio ne répond pas : vérifie qu'elle est branchée, ou choisis-en une autre "
                  "dans les Paramètres")
    if kind in ("LightError", "NotTheCard"):
        return tr("le moteur léger s'est arrêté (détails dans data/moteur-leger.log)")
    if kind in ("DownloadError", "UpdateError", "ValueError"):
        return str(exc) or kind  # phrase déjà écrite par l'appli
    for one in _chain(exc):
        if found := _known(one):
            return found
    return str(exc) or kind
