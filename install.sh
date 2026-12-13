#!/usr/bin/env bash
# Saumon-TTS : installation pour macOS et Linux.
# Python est embarqué dans le dossier "python" de l'application (Python portable
# python-build-standalone) : rien n'est installé sur le système.
set -euo pipefail
cd "$(dirname "$0")"
APP_DIR="$(pwd)"
PYDIR="$APP_DIR/python"
PY="$PYDIR/bin/python3"
PYMINOR="3.11"
FALLBACK_TAG="20250115"
FALLBACK_VER="3.11.11"

echo "=== Saumon-TTS : installation ==="
echo

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS-$ARCH" in
  Linux-x86_64)  TRIPLE="x86_64-unknown-linux-gnu" ;;
  Linux-aarch64) TRIPLE="aarch64-unknown-linux-gnu" ;;
  Darwin-arm64)  TRIPLE="aarch64-apple-darwin" ;;
  Darwin-x86_64)
    echo "Les Mac Intel ne sont pas pris en charge : PyTorch n'y est plus publié."
    echo "Il faut un Mac Apple Silicon (M1 ou plus récent)."
    exit 1 ;;
  *) echo "Système non pris en charge : $OS $ARCH"; exit 1 ;;
esac

fail() { echo; echo "*** L'installation a échoué : $1 ***"; echo "Corrige puis relance ./install.sh (les étapes déjà faites ne sont pas refaites)."; exit 1; }

if [ -x "$PY" ] && ! "$PY" -m pip --version >/dev/null 2>&1; then
  echo "Installation précédente incomplète, on recommence Python."
  rm -rf "$PYDIR"
fi

if [ ! -x "$PY" ]; then
  echo "[1/3] Téléchargement de Python $PYMINOR portable..."
  URL="$(curl -fsSL https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest 2>/dev/null \
        | grep -o "https://[^\"]*/cpython-${PYMINOR//./\\.}\.[0-9]*+[0-9]*-${TRIPLE}-install_only\.tar\.gz" | head -n1 || true)"
  if [ -z "$URL" ]; then
    URL="https://github.com/astral-sh/python-build-standalone/releases/download/${FALLBACK_TAG}/cpython-${FALLBACK_VER}+${FALLBACK_TAG}-${TRIPLE}-install_only.tar.gz"
  fi
  echo "    $URL"
  TMP="$(mktemp -d)"
  curl -fL --progress-bar "$URL" -o "$TMP/python.tar.gz" || fail "téléchargement de Python"
  tar -xzf "$TMP/python.tar.gz" -C "$TMP" || fail "décompression de Python"
  mv "$TMP/python" "$PYDIR"
  rm -rf "$TMP"
fi

PIP=("$PY" -m pip --disable-pip-version-check)
"${PIP[@]}" install --upgrade pip setuptools wheel || fail "mise à jour de pip"

# Carte graphique -> variante de PyTorch. Pour forcer : SAUMON_TORCH=cpu|cuda|rocm|xpu ./install.sh
detect_gpu() {
  case "${SAUMON_TORCH:-}" in cuda|rocm|xpu|cpu) echo "$SAUMON_TORCH"; return ;; esac
  if command -v nvidia-smi >/dev/null 2>&1; then echo cuda; return; fi
  local pci=""
  command -v lspci >/dev/null 2>&1 && pci="$(lspci 2>/dev/null | grep -iE 'vga|3d|display' || true)"
  # Cartes AMD dédiées (Radeon RX / PRO, Instinct) ; les puces graphiques intégrées aux Ryzen sont ignorées.
  if echo "$pci" | grep -iE 'AMD|ATI' | grep -qiE 'Navi|Radeon RX|Radeon Pro|Radeon AI PRO|Instinct|Vega 10|Vega 20'; then echo rocm; return; fi
  if [ -z "$pci" ] && [ -e /dev/kfd ] && grep -qs 0x1002 /sys/class/drm/card*/device/vendor; then echo rocm; return; fi
  # GPU Intel Arc (cartes A/B, puces Core Ultra)
  if echo "$pci" | grep -i 'Intel' | grep -qiE 'Arc|DG2|Battlemage|BMG'; then echo xpu; return; fi
  echo cpu
}

if [ "$OS" = "Darwin" ]; then
  KIND=mps
  TORCH_TAG=""
else
  KIND="$(detect_gpu)"
  case "$KIND" in
    cuda) TORCH_TAG=cu128 ;;
    rocm) TORCH_TAG=rocm6.4 ;;
    *)    TORCH_TAG="$KIND" ;;
  esac
  # Si un autre PyTorch est déjà là (autre carte graphique), on le remplace.
  if ! "$PY" -c "import sys, torch; sys.exit(0 if torch.__version__.endswith('+$TORCH_TAG') else 1)" >/dev/null 2>&1; then
    "${PIP[@]}" uninstall -y torch torchaudio >/dev/null 2>&1 || true
  fi
fi

TORCH=(torch==2.8.0 torchaudio==2.8.0)
case "$KIND" in
  mps)
    echo "[2/3] Installation de PyTorch pour Apple Silicon (GPU Metal)..."
    "${PIP[@]}" install "${TORCH[@]}" || fail "PyTorch" ;;
  cuda)
    echo "[2/3] Carte NVIDIA détectée : installation de PyTorch avec CUDA 12.8 (~3 Go)"
    "${PIP[@]}" install "${TORCH[@]}" --index-url https://download.pytorch.org/whl/cu128 || fail "PyTorch" ;;
  rocm)
    echo "[2/3] Carte AMD détectée : installation de PyTorch avec ROCm 6.4 (~4 Go)"
    "${PIP[@]}" install "${TORCH[@]}" --index-url https://download.pytorch.org/whl/rocm6.4 || fail "PyTorch" ;;
  xpu)
    echo "[2/3] GPU Intel Arc détecté : installation de PyTorch pour Intel (~2 Go)"
    "${PIP[@]}" install "${TORCH[@]}" --index-url https://download.pytorch.org/whl/xpu || fail "PyTorch" ;;
  *)
    echo "[2/3] Pas de carte graphique prise en charge : installation de PyTorch CPU (la synthèse sera lente)"
    "${PIP[@]}" install "${TORCH[@]}" --index-url https://download.pytorch.org/whl/cpu || fail "PyTorch" ;;
esac

echo "[3/3] Installation des autres dépendances..."
"${PIP[@]}" install docopt==0.6.2 || fail "docopt"  # moteur classique (XTTS)
"${PIP[@]}" install -r requirements.txt || fail "dépendances"
# Moteur expressif : sans ses dépendances superflues. L'ancien (Chatterbox, 0.3.0) est retiré.
"${PIP[@]}" uninstall -y chatterbox-tts s3tokenizer conformer resemble-perth >/dev/null 2>&1 || true
"${PIP[@]}" install --no-deps -r requirements-modele.txt || fail "modèle de voix"

chmod +x "$APP_DIR/lancer.sh"
# Rappel laissé par la mise à jour (voir saumon_tts/pending.py) : c'est fait.
rm -f "$APP_DIR/data/installation-a-finir"

if [ "$OS" = "Darwin" ]; then
  # Petite application "Saumon-TTS.app" avec l'icône, à glisser dans le Dock.
  APP="$APP_DIR/Saumon-TTS.app"
  rm -rf "$APP"
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
  cp "$APP_DIR/saumon_tts/assets/icon.icns" "$APP/Contents/Resources/icon.icns"
  cat > "$APP/Contents/MacOS/Saumon-TTS" <<SH
#!/bin/bash
cd "$APP_DIR"
exec "$PY" main.py
SH
  chmod +x "$APP/Contents/MacOS/Saumon-TTS"
  cat > "$APP/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Saumon-TTS</string>
  <key>CFBundleIdentifier</key><string>local.saumon-tts</string>
  <key>CFBundleExecutable</key><string>Saumon-TTS</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSMicrophoneUsageDescription</key><string>Non utilisé.</string>
</dict></plist>
PL
  echo
  echo "Installation terminée. Lance Saumon-TTS.app (ou ./lancer.sh)."
else
  DESKTOP="$APP_DIR/Saumon-TTS.desktop"
  cat > "$DESKTOP" <<DT
[Desktop Entry]
Type=Application
Name=Saumon-TTS
Comment=TTS IA pour Twitch
Exec="$PY" "$APP_DIR/main.py"
Path=$APP_DIR
Icon=$APP_DIR/saumon_tts/assets/icon.png
Terminal=false
Categories=AudioVideo;
DT
  chmod +x "$DESKTOP"
  echo
  echo "Installation terminée. Lance ./lancer.sh, ou copie Saumon-TTS.desktop dans ~/.local/share/applications/"
  if [ "$KIND" = "rocm" ] && ! id -nG | grep -qwE 'render|video'; then
    echo
    echo "Carte AMD : ton compte doit être dans les groupes render et video pour utiliser le GPU :"
    echo "  sudo usermod -aG render,video \$USER   (puis ferme et rouvre ta session)"
  fi
  if ! ldconfig -p 2>/dev/null | grep -q libportaudio; then
    echo
    echo "Attention : la bibliothèque audio PortAudio semble absente. Installe-la, par exemple :"
    echo "  Debian/Ubuntu : sudo apt install libportaudio2 libxcb-cursor0"
    echo "  Fedora        : sudo dnf install portaudio xcb-util-cursor"
    echo "  Arch          : sudo pacman -S portaudio xcb-util-cursor"
  fi
fi
echo "(les modèles de voix, ~1,8 Go et ~5 Go, seront téléchargés au premier usage)"
