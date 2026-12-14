#!/usr/bin/env bash
# Réunit dans un dossier ce qu'il faut pour installer et lancer l'application.
#   bash installateur/paquet.sh windows|unix <dossier>
set -euo pipefail
cd "$(dirname "$0")/.."
DEST="$2"
mkdir -p "$DEST"
cp -r saumon_tts main.py requirements.txt requirements-modele.txt README.md LICENSE "$DEST"/
if [ "$1" = windows ]; then
  # scripts/detect-gpu.ps1 ne sert plus qu'à l'install.bat des versions ≤ 0.4.0, qui reste chez
  # l'utilisateur jusqu'au premier lancement de la nouvelle version. Sans lui, il installerait
  # PyTorch pour le processeur : ne pas le retirer du paquet.
  cp -r scripts "$DEST"/
else
  cp install.sh lancer.sh upgrade.sh "$DEST"/
  chmod +x "$DEST"/*.sh
fi
find "$DEST" -name '__pycache__' -prune -exec rm -rf {} +
