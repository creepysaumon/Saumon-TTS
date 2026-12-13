"""Erreurs techniques traduites en phrases simples."""

import errno
import http.client
import socket
import ssl
import urllib.error

import pytest

from saumon_tts.download import DownloadError
from saumon_tts.errors import explain


@pytest.mark.parametrize("error, words", [
    (urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")), "pas de connexion internet"),
    (OSError("[Errno 11001] getaddrinfo failed"), "pas de connexion internet"),
    (OSError(errno.ENETUNREACH, "Network is unreachable"), "pas de connexion internet"),
    (urllib.error.URLError(TimeoutError("timed out")), "ne répond pas"),
    (ConnectionResetError(10054, "forcibly closed"), "coupée"),
    (http.client.IncompleteRead(b""), "coupée"),
    (urllib.error.HTTPError("u", 404, "Not Found", {}, None), "plus sur le site"),
    (urllib.error.HTTPError("u", 503, "x", {}, None), "code 503"),
    (urllib.error.URLError(ssl.SSLCertVerificationError("expired")), "date et l'heure"),
    (OSError(errno.ENOSPC, "No space left on device"), "disque est plein"),
    (PermissionError(13, "Permission denied", "voix.wav"), "autre programme"),
    (FileNotFoundError(2, "No such file", "voix.wav"), "introuvable : voix.wav"),
    (RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"), "assez de mémoire"),
])
def test_common_errors(error, words):
    assert words in explain(error)


def test_other_errors_are_left_alone():
    assert explain(ValueError("Donne un nom à la voix.")) == "Donne un nom à la voix."
    assert explain(RuntimeError("bizarre")) == "bizarre" and explain(RuntimeError()) == "RuntimeError"
    assert explain(DownloadError("Téléchargement impossible.\nm : x")).startswith("Téléchargement")


def test_audio_output():
    class PortAudioError(Exception):
        pass

    assert "branchée" in explain(PortAudioError("Error opening OutputStream: Invalid device [PaErrorCode -9996]"))


def test_cause_is_explained():
    try:
        try:
            raise socket.gaierror(11001, "getaddrinfo failed")
        except OSError as exc:
            raise RuntimeError("échec") from exc
    except RuntimeError as exc:
        assert "connexion internet" in explain(exc)
