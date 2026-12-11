#!/usr/bin/env bash
# Lance les tests automatiques (aucun son joué, aucun modèle téléchargé).
cd "$(dirname "$0")"
if [ ! -x python/bin/python3 ]; then
  echo "Lance d'abord ./install.sh"
  exit 1
fi
python/bin/python3 -m pytest --version >/dev/null 2>&1 || python/bin/python3 -m pip install --disable-pip-version-check -r requirements-dev.txt
QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}" exec python/bin/python3 -m pytest "$@"
