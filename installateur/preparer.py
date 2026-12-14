"""Prépare dist/runtime : le Python officiel qui fait l'installation (voir saumon_tts/windows_install.py)."""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from saumon_tts.windows_recipe import PYTHON, PYTHON_URL  # noqa: E402

version, digest = PYTHON["3.11"]
data = urllib.request.urlopen(PYTHON_URL.format(version=version), timeout=60).read()
if hashlib.sha256(data).hexdigest() != digest:
    sys.exit("Empreinte du Python de python.org inattendue")
dest = ROOT / "dist" / "runtime"
zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
# « .. » : le dossier de l'application, car runtime devient <application>/.installation
(dest / "python311._pth").write_text("python311.zip\n.\n..\n", encoding="utf-8")
print(f"Python {version} prêt dans {dest}")
