#!/usr/bin/env bash
cd "$(dirname "$0")"
if [ ! -x python/bin/python3 ]; then
  echo "Lance d'abord ./install.sh"
  exit 1
fi
exec python/bin/python3 main.py "$@"
