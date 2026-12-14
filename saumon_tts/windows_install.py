"""Installation et réparation sous Windows : Python embarqué, PyTorch, dépendances, raccourcis.

Lancé de deux façons :
- par l'installateur Saumon-TTS-Setup.exe (--fenetre : l'avancement s'affiche dans sa fenêtre) ;
- par l'application (launch_repair), dans une console, puis l'application se relance (--relancer).

On ne remplace pas un programme ouvert : ce module tourne donc dans une copie du Python de base,
.installation/, jamais dans python/. Bibliothèque standard seulement : c'est lui qui installe le reste.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque
from importlib import metadata
from pathlib import Path

from . import i18n, pending
from .i18n import tr
from .windows_recipe import GET_PIP_URL, PYTHON, PYTHON_URL, RECIPE, TORCH

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ".installation"
STAMP = "python/saumon-recette.txt"
LOG = "data/installation.log"
CANCEL = RUNTIME_DIR + "/annuler"      # créé par l'installateur quand on clique sur Annuler
OLD_SCRIPTS = ("install.bat", "lancer.bat", "lancer-debug.bat", "upgrade.bat")  # jusqu'à la 0.4.0
SHORTCUT = "Saumon-TTS.lnk"
DIAGNOSTIC_SHORTCUT = "Saumon-TTS (diagnostic).lnk"
STEPS = 4
EXIT_FAILED, EXIT_CANCELLED = 1, 2


class InstallError(Exception):
    """Message prêt à être montré."""


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- carte graphique
def display_names() -> list[str]:
    """Cartes vues par Windows."""
    import ctypes
    from ctypes import wintypes

    class Device(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("DeviceName", wintypes.WCHAR * 32),
                    ("DeviceString", wintypes.WCHAR * 128), ("StateFlags", wintypes.DWORD),
                    ("DeviceID", wintypes.WCHAR * 128), ("DeviceKey", wintypes.WCHAR * 128)]

    names: list[str] = []
    device = Device()
    device.cb = ctypes.sizeof(device)
    while ctypes.windll.user32.EnumDisplayDevicesW(None, len(names), ctypes.byref(device), 0):
        names.append(device.DeviceString)
    return list(dict.fromkeys(n for n in names if n))


def choose_torch(names: list[str], forced: str = "", nvidia_smi: bool = False) -> tuple[str, str]:
    """(variante de PyTorch, nom de la carte). SAUMON_TORCH (cuda, rocm, xpu, cpu) force le choix."""
    forced = forced.strip().lower()
    if forced in TORCH:
        return forced, "SAUMON_TORCH"

    def first(*patterns):
        return next((n for n in names if all(re.search(p, n, re.I) for p in patterns)), None)

    nvidia = first("NVIDIA")
    if nvidia or nvidia_smi:
        return "cuda", nvidia or "NVIDIA"
    # PyTorch ROCm pour Windows : Radeon RX 7700 et plus, RX 9000, PRO W7700 et plus, AI PRO R9700.
    amd = first("Radeon", r"RX\s*(9\d{3}|7[7-9]\d{2})|PRO\s*W7[7-9]00|R9700")
    if amd:
        return "rocm", amd
    intel = first("Intel", "Arc")  # cartes A/B et puces Core Ultra
    if intel:
        return "xpu", intel
    return "cpu", names[0] if names else ""


# --------------------------------------------------------------------------- affichage
class Screen:
    """Avancement : dans la fenêtre de l'installateur (lignes codées) ou dans la console."""

    def __init__(self, window: bool):
        self.window = window
        self._percent = -1

    def step(self, number: int, text: str):
        self._percent = -1
        print(f"@etape {number} {text}" if self.window else f"\n[{number}/{STEPS}] {text}", flush=True)

    def percent(self, value: int):
        if value != self._percent:
            self._percent = value
            print(f"@avance {value}" if self.window else f"\r      {value} %  ", end="\n" if self.window else "",
                  flush=True)

    def detail(self, text: str):
        if self.window:
            print(f"@detail {text}", flush=True)

    def error(self, text: str):
        print("@erreur " + text.replace("\n", " ") if self.window else f"\n*** {text}", flush=True)


# --------------------------------------------------------------------------- installation
class Installer:
    def __init__(self, root: Path, screen: Screen, runtime: Path | None = None):
        self.root = Path(root)
        self.screen = screen
        self.runtime = runtime or Path(sys.executable).parent
        self.python_dir = self.root / "python"
        self.python = self.python_dir / "python.exe"
        self.log_path = self.root / LOG

    # ----- outils
    def log(self, text: str):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as out:
            out.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")

    def check_cancel(self):
        if (self.root / CANCEL).exists():
            raise Cancelled

    def run(self, command: list, check: bool = True) -> int:
        """Lance un programme : tout va dans le journal, l'avancement à l'écran, et on peut annuler."""
        self.check_cancel()
        command = [str(c) for c in command]
        self.log("> " + " ".join(command))
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
        proc = subprocess.Popen(command, cwd=self.root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        done = threading.Event()

        def watch():
            while not done.wait(0.5):
                if (self.root / CANCEL).exists():
                    proc.kill()
                    return

        threading.Thread(target=watch, daemon=True).start()
        last: deque[str] = deque(maxlen=3)
        with open(self.log_path, "a", encoding="utf-8") as log:
            for line in proc.stdout:
                line = line.strip()
                progress = re.fullmatch(r"Progress (\d+) of (\d+)", line)
                if progress and int(progress[2]):
                    self.screen.percent(int(progress[1]) * 100 // int(progress[2]))
                elif line and not progress:
                    log.write(line + "\n")
                    last.append(line)
                    self.screen.detail(line)
        code = proc.wait()
        done.set()
        self.check_cancel()
        if code and check:
            errors = [x for x in last if "error" in x.lower()] or list(last)
            raise InstallError(" ".join(errors) or f"{Path(command[0]).name} : code {code}")
        return code

    def pip(self, *args, check: bool = True) -> int:
        return self.run([self.python, "-m", "pip", *args], check)

    def pip_install(self, *args) -> int:
        return self.pip("install", "--no-warn-script-location", "--progress-bar", "raw", *args)

    def download(self, url: str, dest: Path):
        """Avec curl.exe, fourni par Windows : il utilise les certificats du système, même jamais servis."""
        self.run(["curl.exe", "-fsSL", "--retry", "3", "-o", dest, url])

    # ----- étapes
    def wait_for_app(self, seconds: float = 20):
        """L'application doit être fermée avant de remplacer ses fichiers."""
        end = time.monotonic() + seconds
        while True:
            try:
                for name in ("python.exe", "pythonw.exe"):
                    if (self.python_dir / name).exists():
                        open(self.python_dir / name, "r+b").close()  # refusé si le programme tourne
                return
            except PermissionError:
                self.check_cancel()
                if time.monotonic() > end:
                    raise InstallError(tr("Saumon-TTS est encore ouvert : ferme-le, puis recommence."))
                time.sleep(0.5)

    def install_python(self, short: str):
        """Python embarqué dans python/ : rien n'est installé sur le système."""
        tag = short.replace(".", "")
        complete = (self.python_dir / "Lib" / "site-packages" / "pip").is_dir()
        if self.python_dir.exists() and not (complete and (self.python_dir / f"python{tag}._pth").is_file()):
            shutil.rmtree(self.python_dir)  # autre version (changement de carte) ou installation coupée
        self.python_dir.mkdir(exist_ok=True)
        if short == "{}.{}".format(*sys.version_info[:2]) and (self.runtime / f"python{tag}._pth").is_file():
            copy_base(self.runtime, self.python_dir)
        elif not self.python.is_file():
            version, digest = PYTHON[short]
            archive = self.python_dir / "python.zip"
            self.download(PYTHON_URL.format(version=version), archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                raise InstallError(tr("Le fichier téléchargé est corrompu (empreinte SHA-256 différente)."))
            with zipfile.ZipFile(archive) as z:
                z.extractall(self.python_dir)
            archive.unlink()
        # Active site-packages et ajoute le dossier de l'application au chemin Python
        (self.python_dir / f"python{tag}._pth").write_text(
            f"python{tag}.zip\n.\n..\nLib\\site-packages\nimport site\n", encoding="utf-8")
        if not (self.python_dir / "Lib" / "site-packages" / "pip").is_dir():
            script = self.python_dir / "get-pip.py"
            self.download(GET_PIP_URL, script)
            self.run([self.python, script, "--no-warn-script-location"])
            script.unlink()
        self.pip_install("--upgrade", "pip", "setuptools", "wheel")

    def forget_damaged(self):
        """pip ne voit pas les fichiers effacés (antivirus, disque) : il réinstallera ces paquets."""
        site = self.python_dir / "Lib" / "site-packages"
        for dist in list(metadata.distributions(path=[str(site)])):
            missing = next((f for f in dist.files or [] if f.suffix in (".py", ".pyd", ".dll")
                            and ".." not in f.parts and not (site / f).is_file()), None)
            if missing:
                self.log(f"Paquet abîmé : {dist.metadata['Name']} (manque {missing})")
                shutil.rmtree(dist._path, ignore_errors=True)

    def install_torch(self, kind: str):
        _, suffix, gigabytes, commands = TORCH[kind]
        site = self.python_dir / "Lib" / "site-packages"
        found = {d.metadata["Name"]: d.version for d in metadata.distributions(path=[str(site)])}
        if not all(found.get(name, "").endswith(suffix) for name in ("torch", "torchaudio")):
            free = shutil.disk_usage(self.root).free / 1e9
            if free < gigabytes:
                raise InstallError(tr("Pas assez de place sur le disque : il faut {needed} Go libres, il en reste {free}.",
                                      needed=gigabytes, free=f"{free:.1f}"))
            self.pip("uninstall", "-y", "torch", "torchaudio", check=False)  # celui d'une autre carte
        for args in commands:
            self.pip_install(*args)

    def install_dependencies(self):
        # docopt (moteur classique) n'existe qu'en source : compilé sans isolation (limite du Python portable)
        self.pip_install("--no-build-isolation", "docopt==0.6.2")
        self.pip_install("-r", "requirements.txt")
        # Moteur expressif : sans ses dépendances superflues. L'ancien (Chatterbox, 0.3.0) est retiré.
        self.pip("uninstall", "-y", "chatterbox-tts", "s3tokenizer", "conformer", "resemble-perth", check=False)
        self.pip_install("--no-deps", "-r", "requirements-modele.txt")

    def install(self):
        self.log("Installation")
        self.wait_for_app()
        kind, card = choose_torch(display_names(), os.environ.get("SAUMON_TORCH", ""),
                                  bool(shutil.which("nvidia-smi")))
        self.log(f"Carte : {card or '?'} -> {kind}")
        self.screen.step(1, tr("Préparation de Python"))
        self.install_python(TORCH[kind][0])
        self.forget_damaged()
        if kind == "cpu":
            text = tr("PyTorch pour le processeur : aucune carte graphique prise en charge, la voix sera lente")
        else:
            text = tr("PyTorch pour {card} : 2 à 3 Go à télécharger", card=card)
        self.screen.step(2, text)
        self.install_torch(kind)
        self.screen.step(3, tr("Autres composants"))
        self.install_dependencies()
        self.screen.step(4, tr("Raccourcis"))
        make_shortcuts(self.root)
        (self.root / STAMP).write_text(str(RECIPE), encoding="utf-8")
        (self.root / pending.INSTALL_MARK).unlink(missing_ok=True)  # seulement une fois tout installé
        self.log("Installation terminée")


def copy_base(source: Path, dest: Path):
    """Le Python de base, sans les paquets : les fichiers de son dossier, pas les sous-dossiers."""
    dest.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.suffix.lower() in (".exe", ".dll", ".pyd", ".cat") or re.fullmatch(r"python\d+\.zip", path.name):
            shutil.copyfile(path, dest / path.name)


def outdated(root: Path = ROOT) -> bool:
    """PyTorch ou Python d'une ancienne recette : cas de ceux qui sautent des versions."""
    if not (Path(root) / "python").is_dir():
        return False  # dossier de développement
    try:
        return int((Path(root) / STAMP).read_text(encoding="utf-8")) < RECIPE
    except (OSError, ValueError):
        return RECIPE > 1  # installé par install.bat


# --------------------------------------------------------------------------- raccourcis
def make_shortcut(path: Path, target: Path, arguments: str, folder: Path, icon: Path):
    """Crée un .lnk avec l'interface de Windows (IShellLinkW), sans PowerShell."""
    import ctypes
    import uuid
    from ctypes import HRESULT, POINTER, byref, c_int, c_void_p, c_wchar_p

    def guid(text):
        return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)

    def call(obj, index, types, *args):
        table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        return ctypes.WINFUNCTYPE(HRESULT, c_void_p, *types)(table[index])(obj, *args)

    def release(obj):
        table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(table[2])(obj)

    ole = ctypes.OleDLL("ole32")
    started = ctypes.windll.ole32.CoInitialize(None) >= 0  # négatif : déjà prêt dans un autre mode
    link, file = c_void_p(), c_void_p()
    try:
        ole.CoCreateInstance(guid("00021401-0000-0000-C000-000000000046"), None, 1,
                             guid("000214F9-0000-0000-C000-000000000046"), byref(link))
        call(link, 20, [c_wchar_p], str(target))          # SetPath
        call(link, 11, [c_wchar_p], arguments)            # SetArguments
        call(link, 9, [c_wchar_p], str(folder))           # SetWorkingDirectory
        call(link, 17, [c_wchar_p, c_int], str(icon), 0)  # SetIconLocation
        call(link, 7, [c_wchar_p], "Saumon-TTS")          # SetDescription
        call(link, 0, [c_void_p, c_void_p], guid("0000010B-0000-0000-C000-000000000046"), byref(file))
        call(file, 6, [c_wchar_p, c_int], str(path), 1)   # IPersistFile.Save
    finally:
        for obj in (file, link):
            if obj:
                release(obj)
        if started:
            ctypes.windll.ole32.CoUninitialize()


def make_shortcuts(root: Path):
    root = Path(root)
    icon = root / "saumon_tts" / "assets" / "icon.ico"
    make_shortcut(root / SHORTCUT, root / "python" / "pythonw.exe", "main.py", root, icon)
    make_shortcut(root / DIAGNOSTIC_SHORTCUT, root / "python" / "python.exe", "main.py --diagnostic", root, icon)


# --------------------------------------------------------------------------- appelé par l'application
def remove_old_scripts(root: Path = ROOT) -> bool:
    """Retire les .bat des versions jusqu'à 0.4.0. True s'il y en avait : l'utilisateur doit le savoir.

    Les raccourcis sont créés d'abord : il reste toujours de quoi lancer l'application.
    """
    root = Path(root)
    found = [root / name for name in OLD_SCRIPTS if (root / name).is_file()]
    if not found or not (root / "python" / "pythonw.exe").is_file():
        return False
    make_shortcuts(root)
    removed = False
    for path in found:
        try:
            path.unlink()
            removed = True
        except OSError:  # tenu par un antivirus : sans conséquence
            pass
    return removed


def remove_runtime(root: Path = ROOT):
    """Jette .installation/ après usage, sauf si une installation est en cours."""
    folder = Path(root) / RUNTIME_DIR
    try:
        (folder / "python.exe").unlink(missing_ok=True)  # refusé tant qu'il tourne
    except OSError:
        return
    shutil.rmtree(folder, ignore_errors=True)


def launch_repair(root: Path = ROOT):
    """Ouvre la réparation dans sa propre fenêtre. L'application doit se fermer juste après."""
    root = Path(root)
    runtime = root / RUNTIME_DIR
    copy_base(root / "python", runtime)
    (runtime / Path(CANCEL).name).unlink(missing_ok=True)
    tag = "{}{}".format(*sys.version_info[:2])
    (runtime / f"python{tag}._pth").write_text(f"python{tag}.zip\n.\n..\n", encoding="utf-8")
    subprocess.Popen([str(runtime / "python.exe"), "-m", "saumon_tts.windows_install", "--relancer"], cwd=str(root),
                     env={**os.environ, "SAUMON_TTS_LANG": i18n.current_language()},
                     creationflags=subprocess.CREATE_NEW_CONSOLE)


# --------------------------------------------------------------------------- ligne de commande
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Installe ou répare Saumon-TTS (Windows)")
    parser.add_argument("--fenetre", action="store_true", help="avancement pour la fenêtre de l'installateur")
    parser.add_argument("--langue", default="auto")
    parser.add_argument("--relancer", action="store_true", help="ouvre l'application à la fin")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    i18n.set_language(i18n.resolve(args.langue))
    screen = Screen(args.fenetre)
    installer = Installer(ROOT, screen)
    if not args.fenetre:
        print("=== Saumon-TTS ===\n" + tr("Tes réglages, tes voix et le modèle sont conservés."))
    try:
        installer.install()
        code = 0
    except Cancelled:
        code = EXIT_CANCELLED
    except (InstallError, OSError) as exc:
        installer.log(f"ÉCHEC : {exc}")
        screen.error(tr("L'installation a échoué : {error}", error=exc) + "\n"
                     + tr("Recommence : les étapes déjà faites seront plus rapides. Journal : {path}",
                          path=installer.log_path))
        code = EXIT_FAILED
    if args.relancer:
        if code == 0:
            subprocess.Popen([str(installer.python_dir / "pythonw.exe"), "main.py"], cwd=str(ROOT))
        else:
            input("\n" + tr("Appuie sur Entrée pour fermer."))
    return code


if __name__ == "__main__":
    sys.exit(main())
