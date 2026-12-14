"""Essai complet de l'installateur, sur une machine jetable de GitHub (jamais sur un vrai PC).

    python installateur/essai.py

Installe sans fenêtre (PyTorch pour processeur), ouvre l'application, abîme puis répare, met à jour
une vraie version 0.4.0 avec son propre code de mise à jour, puis désinstalle.
"""

import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
APP = Path(os.environ["RUNNER_TEMP"]) / "Saumon é TTS"  # espace et accent : comme chez les gens
OLD = "https://github.com/creepysaumon/Saumon-TTS/releases/download/v0.4.0/Saumon-TTS-v0.4.0-windows.zip"
ENV = {**os.environ, "SAUMON_TORCH": "cpu", "QT_QPA_PLATFORM": "offscreen", "SAUMON_TTS_NO_UPDATE_CHECK": "1",
       "PYTHONIOENCODING": "utf-8"}

OPEN_WINDOW = """
import sys
sys.path.insert(0, '.')
from PySide6.QtWidgets import QMessageBox
asked = []
def answer(*a, **k):
    asked.append(a[2]); return QMessageBox.No
QMessageBox.question = QMessageBox.warning = answer
from PySide6.QtWidgets import QApplication
app = QApplication([])
from saumon_tts import __version__, gui
win = gui.MainWindow(); win.show(); win.show_startup_notices(); app.processEvents(); win.close()
print('OUVERTE', __version__, asked)
"""


def run(command, cwd=APP, code=0):
    print(">", *command[:3], flush=True)
    out = subprocess.run([str(c) for c in command], cwd=cwd, env=ENV, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    print(out.stdout[-3000:], out.stderr[-3000:], flush=True)
    assert out.returncode == code, out.returncode
    return out.stdout


def open_window() -> str:
    out = run([APP / "python" / "python.exe", "-c", OPEN_WINDOW])
    assert "OUVERTE" in out
    return out


def repair():
    """Comme launch_repair, sans la fenêtre ni la relance."""
    code = ("import sys; sys.path.insert(0, '.'); from pathlib import Path; from saumon_tts import windows_install as w; "
            "w.subprocess.Popen = lambda *a, **k: None; w.launch_repair(Path('.').resolve())")
    run([APP / "python" / "python.exe", "-c", code])
    run([APP / ".installation" / "python.exe", "-m", "saumon_tts.windows_install", "--langue", "fr"])


def setup():
    log = DIST / "installateur.log"
    subprocess.run([str(DIST / "Saumon-TTS-Setup.exe"), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/LANG=fr",
                    f"/DIR={APP}", f"/LOG={log}"], env=ENV, timeout=2400)
    print(log.read_text(encoding="utf-8-sig", errors="replace")[-5000:])
    journal = APP / "data" / "installation.log"
    print(journal.read_text(encoding="utf-8")[-1500:] if journal.exists() else "pas de journal d'installation")


print("=== Installation neuve")
setup()
assert (APP / "python" / "saumon-recette.txt").is_file(), "installation inachevée"
assert (APP / "Saumon-TTS.lnk").is_file() and not (APP / ".installation").exists()
assert not list(APP.glob("*.bat"))
assert "[]" in open_window()
(APP / "config" / "voices" / "temoin").mkdir(parents=True)
(APP / "config" / "voices" / "temoin" / "sample_0.wav").write_bytes(b"temoin")

print("=== Réparation d'un composant effacé")
site = APP / "python" / "Lib" / "site-packages"
(site / "sounddevice.py").unlink()
(site / "einops" / "einops.py").unlink()
repair()
assert (site / "sounddevice.py").is_file() and (site / "einops" / "einops.py").is_file()
open_window()

print("=== Mise à jour d'une vraie 0.4.0, par son propre code")
archive = DIST / "ancienne.zip"
urllib.request.urlretrieve(OLD, archive)
shutil.rmtree(APP / "saumon_tts")
with zipfile.ZipFile(archive) as z:
    z.extractall(DIST / "ancienne")
shutil.copytree(next((DIST / "ancienne").iterdir()), APP, dirs_exist_ok=True)
(APP / "python" / "saumon-recette.txt").unlink()
for link in APP.glob("*.lnk"):
    link.unlink()
new = shutil.make_archive(str(DIST / "Saumon-TTS-essai-windows"), "zip", DIST, "Saumon-TTS")
out = run([APP / "python" / "python.exe", "-c",
           "import sys; from pathlib import Path; from saumon_tts import updater as u; "
           "print(u.apply_update(Path(sys.argv[1]), Path('.').resolve()))", new])
print("Ancien install.bat encore là avant le premier lancement :", (APP / "install.bat").is_file())
out = open_window()
assert ".bat ont disparu" in out
assert not list(APP.glob("*.bat")) and (APP / "Saumon-TTS.lnk").is_file()
assert ".bat" not in open_window()  # annoncé une seule fois

print("=== Désinstallation")
subprocess.run([str(APP / "unins000.exe"), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], timeout=600)
for _ in range(60):  # le désinstalleur continue un instant dans une copie de lui-même
    if not (APP / "python").exists() and not (APP / "unins000.exe").exists():
        break
    time.sleep(2)
left = sorted(p.relative_to(APP).as_posix() for p in APP.rglob("*") if p.is_file())
print("Restent :", left)
assert "config/voices/temoin/sample_0.wav" in left and all(p.startswith("config/") for p in left)
print("=== Tout est bon")
sys.exit(0)
