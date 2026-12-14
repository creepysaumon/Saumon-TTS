"""Installation et réparation sous Windows (pip, téléchargements et raccourcis simulés)."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from saumon_tts import pending, windows_install as wi
from saumon_tts.windows_recipe import PYTHON, RECIPE, TORCH

ROOT = Path(__file__).resolve().parent.parent
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows")


def add_package(root, name, version, files):
    site = root / "python" / "Lib" / "site-packages"
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    (info / "RECORD").write_text("".join(f"{f},,\n" for f in files), encoding="utf-8")
    for f in files:
        (site / f).parent.mkdir(parents=True, exist_ok=True)
        (site / f).write_text("", encoding="utf-8")
    return info


@pytest.fixture
def app(tmp_path):
    """Une application copiée, pas encore installée, et le Python qui fait l'installation."""
    root, tag = tmp_path / "app", "{}{}".format(*sys.version_info[:2])
    (root / "data").mkdir(parents=True)
    (root / pending.INSTALL_MARK).write_text("", encoding="utf-8")
    runtime = root / wi.RUNTIME_DIR
    runtime.mkdir()
    for name in ("python.exe", "pythonw.exe", f"python{tag}.dll", f"python{tag}.zip", f"python{tag}._pth", "_ssl.pyd", "notes.txt"):
        (runtime / name).write_text(name, encoding="utf-8")
    return root


@pytest.fixture
def installer(app, monkeypatch):
    calls, shortcuts = [], []
    current = "{}.{}".format(*sys.version_info[:2])
    monkeypatch.setattr(wi, "display_names", lambda: ["NVIDIA GeForce RTX 4070"])
    monkeypatch.setattr(wi.shutil, "which", lambda name: None)
    monkeypatch.setattr(wi, "make_shortcuts", shortcuts.append)
    monkeypatch.setattr(wi.shutil, "disk_usage", lambda path: type("Usage", (), {"free": 100e9}))
    monkeypatch.delenv("SAUMON_TORCH", raising=False)
    monkeypatch.setitem(TORCH, "cuda", (current, *TORCH["cuda"][1:]))

    def run(self, command, check=True):
        self.check_cancel()
        calls.append([str(c) for c in command])
        if calls[-1][1].endswith("get-pip.py"):
            (self.python_dir / "Lib" / "site-packages" / "pip").mkdir(parents=True)
        elif calls[-1][0] == "curl.exe":
            Path(calls[-1][-2]).write_bytes(b"telecharge")
        return 0

    monkeypatch.setattr(wi.Installer, "run", run)
    made = wi.Installer(app, wi.Screen(window=True), app / wi.RUNTIME_DIR)
    made.calls, made.shortcuts = calls, shortcuts
    return made


def pip_lines(installer):
    return [" ".join(c[3:]) for c in installer.calls if c[1:3] == ["-m", "pip"]]


def test_fresh_install(app, installer, capsys):
    installer.install()
    python = app / "python"
    assert (python / "pythonw.exe").is_file() and not (python / "notes.txt").exists()
    (pth,) = python.glob("*._pth")
    assert pth.read_text(encoding="utf-8").splitlines()[1:] == [".", "..", "Lib\\site-packages", "import site"]
    lines = pip_lines(installer)
    torch = next(i for i, x in enumerate(lines) if "torch==2.8.0" in x and "whl/cu128" in x)
    deps = next(i for i, x in enumerate(lines) if x.endswith("-r requirements.txt"))
    model = next(i for i, x in enumerate(lines) if "--no-deps -r requirements-modele.txt" in x)
    assert torch < deps < model
    assert installer.shortcuts == [app]
    assert not pending.install_pending(app) and (app / wi.STAMP).read_text() == str(RECIPE)
    steps = re.findall(r"^@etape (\d)", capsys.readouterr().out, re.M)
    assert steps == ["1", "2", "3", "4"]  # lu par installateur/Saumon-TTS.iss


def test_failure_keeps_the_reminder(app, installer, monkeypatch):
    monkeypatch.setattr(installer, "install_dependencies", lambda: (_ for _ in ()).throw(wi.InstallError("réseau")))
    with pytest.raises(wi.InstallError):
        installer.install()
    assert pending.install_pending(app) and not (app / wi.STAMP).exists()


def test_repair_keeps_what_is_there(app, installer):
    installer.install()
    for name in ("torch", "torchaudio"):
        add_package(app, name, "2.8.0+cu128", [f"{name}/__init__.py"])
    good = add_package(app, "six", "1.17.0", ["six.py"])
    bad = add_package(app, "einops", "0.8.2", ["einops/__init__.py", "einops/einops.py"])
    (app / "python" / "Lib" / "site-packages" / "einops" / "einops.py").unlink()
    installer.calls.clear()
    installer.install()
    assert good.is_dir() and not bad.exists()  # pip réinstallera le paquet abîmé
    assert not any("get-pip" in " ".join(c) for c in installer.calls)
    assert not any(x.startswith("uninstall -y torch") for x in pip_lines(installer))


def test_other_card_replaces_torch(app, installer, monkeypatch):
    installer.install()
    for name in ("torch", "torchaudio"):
        add_package(app, name, "2.8.0+cpu", [f"{name}/__init__.py"])
    installer.calls.clear()
    installer.install()
    assert "uninstall -y torch torchaudio" in pip_lines(installer)


def test_amd_needs_another_python_with_the_right_digest(app, installer):
    other = next(v for v in PYTHON if v != "{}.{}".format(*sys.version_info[:2]))
    with pytest.raises(wi.InstallError, match="corrompu"):
        installer.install_python(other)
    assert PYTHON[other][0] in installer.calls[0][-1]


def test_not_enough_space(app, installer, monkeypatch):
    monkeypatch.setattr(wi.shutil, "disk_usage", lambda path: type("Usage", (), {"free": 1e9}))
    with pytest.raises(wi.InstallError, match="place"):
        installer.install()


def test_cancel(app, installer):
    (app / wi.CANCEL).write_text("1")
    with pytest.raises(wi.Cancelled):
        installer.install()


def test_run_reports_progress_and_errors(app, capsys):
    installer = wi.Installer(app, wi.Screen(window=True))
    code = "print('Progress 50 of 200'); print('ERROR: introuvable'); print('fin'); raise SystemExit(3)"
    with pytest.raises(wi.InstallError, match="introuvable"):
        installer.run([sys.executable, "-c", code])
    out = capsys.readouterr().out
    assert "@avance 25" in out and "@detail fin" in out
    assert "introuvable" in (app / wi.LOG).read_text(encoding="utf-8")
    assert installer.run([sys.executable, "-c", code], check=False) == 3


def test_outdated_recipe(app, monkeypatch):
    assert not wi.outdated(app)  # pas de dossier python : dossier de développement
    (app / "python").mkdir()
    assert not wi.outdated(app)  # installé par install.bat : recette 1
    monkeypatch.setattr(wi, "RECIPE", RECIPE + 1)
    assert wi.outdated(app)
    (app / wi.STAMP).write_text(str(RECIPE + 1))
    assert not wi.outdated(app)


def test_old_scripts_are_removed_after_the_shortcuts(app, monkeypatch):
    seen = []
    monkeypatch.setattr(wi, "make_shortcuts", lambda root: seen.append((root / "lancer.bat").exists()))
    for name in (*wi.OLD_SCRIPTS, "a-moi.bat"):
        (app / name).write_text("@echo off\n")
    assert not wi.remove_old_scripts(app)  # pas de Python : rien d'autre pour lancer l'application
    (app / "python").mkdir()
    (app / "python" / "pythonw.exe").write_text("")
    assert wi.remove_old_scripts(app) and seen == [True]
    assert [p.name for p in app.glob("*.bat")] == ["a-moi.bat"]
    assert not wi.remove_old_scripts(app)  # annoncé une seule fois


def test_launch_repair_runs_outside_the_replaced_python(app, monkeypatch):
    (app / wi.RUNTIME_DIR).rename(app / "python")
    started = []
    monkeypatch.setattr(wi.subprocess, "CREATE_NEW_CONSOLE", 16, raising=False)
    monkeypatch.setattr(wi.subprocess, "Popen", lambda command, **kw: started.append((command, kw)))
    wi.launch_repair(app)
    ((command, kw),) = started
    assert Path(command[0]) == app / wi.RUNTIME_DIR / "python.exe" and "--relancer" in command
    assert kw["cwd"] == str(app) and (app / wi.RUNTIME_DIR / "_ssl.pyd").is_file()
    wi.remove_runtime(app)
    assert not (app / wi.RUNTIME_DIR).exists()


@windows_only
def test_real_shortcut(tmp_path):
    path = tmp_path / "Saumon é.lnk"
    wi.make_shortcut(path, Path(sys.executable), "main.py --diagnostic", tmp_path, ROOT / "saumon_tts/assets/icon.ico")
    code = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{path}'); "
            "ConvertTo-Json @($s.TargetPath, $s.Arguments, $s.WorkingDirectory)")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", code], capture_output=True, text=True, timeout=60)
    target, arguments, folder = json.loads(out.stdout)
    assert Path(target) == Path(sys.executable) and arguments == "main.py --diagnostic"
    assert Path(folder).name == tmp_path.name


@windows_only
def test_real_display_list():
    assert all(isinstance(n, str) and n for n in wi.display_names())


def test_no_bat_left():
    tracked = [p.name for p in ROOT.iterdir() if p.suffix.lower() in (".bat", ".cmd")]
    assert not tracked
    script = (ROOT / "installateur" / "Saumon-TTS.iss").read_text(encoding="utf-8")
    assert "PrivilegesRequired=lowest" in script
    for code in ("@etape ", "@avance ", "@detail ", "@erreur "):
        assert code in script
