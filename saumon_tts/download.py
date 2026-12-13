"""Téléchargement des modèles et des programmes de voix."""

from __future__ import annotations


class DownloadError(RuntimeError):
    """Fichier impossible à obtenir (connexion, site, place sur le disque...)."""
