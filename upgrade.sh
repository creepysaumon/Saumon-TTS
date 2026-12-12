#!/usr/bin/env bash
# Met à jour Saumon-TTS vers la dernière version publiée sur GitHub.
# Ta personnalisation (dossier config : réglages, voix, sons) et le modèle (dossier data) sont conservés.
# Tout est dans une fonction : bash la lit en entier avant de l'exécuter,
# ce fichier peut donc être remplacé pendant la mise à jour.
main() {
  cd "$(dirname "$0")" || exit 1
  if [ ! -x python/bin/python3 ]; then
    echo "Lance d'abord ./install.sh"
    exit 1
  fi
  echo "=== Saumon-TTS : mise à jour ==="
  echo "Ferme Saumon-TTS avant de continuer."
  echo
  python/bin/python3 -m saumon_tts.updater "$@"
  local code=$?
  if [ "$code" -eq 10 ]; then
    echo
    exec bash install.sh
  fi
  exit "$code"
}
main "$@"
