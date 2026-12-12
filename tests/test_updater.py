"""Mise à jour vers la dernière release GitHub (sans réseau : archives fabriquées ici)."""

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from saumon_tts import updater

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- outils
def make_install(root: Path, version="0.1.1", requirements="numpy\n", extra_code=None):
    """Une installation existante, avec données utilisateur."""
    (root / "saumon_tts").mkdir(parents=True)
    (root / "saumon_tts" / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (root / "saumon_tts" / "gui.py").write_text("ANCIEN = True\n", encoding="utf-8")
    (root / "saumon_tts" / "__pycache__").mkdir()
    (root / "saumon_tts" / "__pycache__" / "gui.cpython-311.pyc").write_bytes(b"vieux")
    for name, text in (extra_code or {}).items():
        (root / "saumon_tts" / name).write_text(text, encoding="utf-8")
    (root / "main.py").write_text("# ancien\n", encoding="utf-8")
    (root / "requirements.txt").write_text(requirements, encoding="utf-8")
    (root / "install.bat").write_text("@echo off\n", encoding="utf-8")
    (root / "install.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    # Données à conserver
    (root / "config.json").write_text('{"tts": {"command": "!parle"}}', encoding="utf-8")
    (root / "config" / "voices" / "lea").mkdir(parents=True)
    (root / "config" / "config.json").write_text('{"ui": {"language": "fr"}}', encoding="utf-8")
    (root / "config" / "voices" / "lea" / "sample_0.wav").write_bytes(b"lea")
    voice = root / "data" / "voices" / "saumon"
    voice.mkdir(parents=True)
    (voice / "voice.json").write_text('{"name": "Saumon"}', encoding="utf-8")
    (voice / "sample_0.wav").write_bytes(b"RIFF....")
    (root / "data" / "models").mkdir()
    (root / "data" / "models" / "model.pth").write_bytes(b"poids")
    (root / "python").mkdir()
    (root / "python" / "python.exe").write_bytes(b"MZ")
    (root / "Saumon-TTS.lnk").write_bytes(b"raccourci")
    return root


def release_files(version="0.2.0", requirements="numpy\n", install_bat="@echo off\n"):
    return {
        "saumon_tts/__init__.py": f'__version__ = "{version}"\n',
        "saumon_tts/gui.py": "NOUVEAU = True\n",
        "saumon_tts/updater.py": "# nouveau module\n",
        "main.py": "# nouveau\n",
        "requirements.txt": requirements,
        "install.bat": install_bat,
        "install.sh": "#!/bin/sh\n",
        "upgrade.bat": "@echo off\n",
        "scripts/detect-gpu.ps1": "# gpu\n",
        "README.md": "# Saumon-TTS\n",
    }


def make_zip(path: Path, files: dict, top="Saumon-TTS-v0.2.0") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(f"{top}/{name}" if top else name, text)
    return path


def make_tar(path: Path, files: dict, top="Saumon-TTS-v0.2.0") -> Path:
    with tarfile.open(path, "w:gz") as t:
        for name, text in files.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size = len(data)
            info.mode = 0o755 if name.endswith(".sh") else 0o644
            t.addfile(info, io.BytesIO(data))
    return path


def assert_user_data_kept(root: Path):
    assert json.loads((root / "config.json").read_text(encoding="utf-8")) == {"tts": {"command": "!parle"}}
    assert (root / "data" / "voices" / "saumon" / "voice.json").read_text(encoding="utf-8") == '{"name": "Saumon"}'
    assert (root / "data" / "voices" / "saumon" / "sample_0.wav").read_bytes() == b"RIFF...."
    assert (root / "data" / "models" / "model.pth").read_bytes() == b"poids"
    assert (root / "python" / "python.exe").read_bytes() == b"MZ"
    assert (root / "Saumon-TTS.lnk").read_bytes() == b"raccourci"
    assert json.loads((root / "config" / "config.json").read_text(encoding="utf-8")) == {"ui": {"language": "fr"}}
    assert (root / "config" / "voices" / "lea" / "sample_0.wav").read_bytes() == b"lea"


# --------------------------------------------------------------------------- versions
@pytest.mark.parametrize("candidate, current, newer", [
    ("v0.2.0", "0.1.1", True),
    ("0.1.2", "0.1.1", True),
    ("v0.1.10", "0.1.9", True),
    ("v1.0", "0.9.9", True),
    ("v0.1.1", "0.1.1", False),
    ("v0.1.1", "0.1.1.0", False),
    ("v0.1.0", "0.1.1", False),
])
def test_is_newer(candidate, current, newer):
    assert updater.is_newer(candidate, current) is newer


def test_parse_version_rejects_garbage():
    with pytest.raises(ValueError):
        updater.parse_version("latest")


def test_asset_chosen_for_platform():
    data = {
        "tag_name": "v0.2.0", "html_url": "https://github.com/x/releases/tag/v0.2.0",
        "assets": [
            {"name": "Saumon-TTS-v0.2.0-windows.zip", "browser_download_url": "https://dl/win.zip"},
            {"name": "Saumon-TTS-v0.2.0-macos-linux.tar.gz", "browser_download_url": "https://dl/nix.tgz"},
            {"name": "SHA256SUMS.txt", "browser_download_url": "https://dl/sums"},
        ],
    }
    win = updater.release_from_json(data, "win32")
    assert (win.version, win.asset_url, win.sums_url) == ("0.2.0", "https://dl/win.zip", "https://dl/sums")
    assert updater.release_from_json(data, "darwin").asset_url == "https://dl/nix.tgz"
    assert updater.release_from_json(data, "linux").asset_name.endswith("-macos-linux.tar.gz")


def test_release_without_package_for_system():
    with pytest.raises(updater.UpdateError, match="paquet"):
        updater.release_from_json({"tag_name": "v0.2.0", "assets": []}, "win32")


def test_expected_hash():
    sums = "abc123  Saumon-TTS-v0.2.0-windows.zip\ndef456 *Saumon-TTS-v0.2.0-macos-linux.tar.gz\n"
    assert updater.expected_hash(sums, "Saumon-TTS-v0.2.0-windows.zip") == "abc123"
    assert updater.expected_hash(sums, "Saumon-TTS-v0.2.0-macos-linux.tar.gz") == "def456"
    assert updater.expected_hash(sums, "autre.zip") is None


def test_check_for_update(monkeypatch):
    info = updater.ReleaseInfo("0.2.0", "v0.2.0", "page", "a.zip", "url", None)
    monkeypatch.setattr(updater, "fetch_latest_release", lambda: info)
    assert updater.check_for_update("0.1.1") is info
    assert updater.check_for_update("0.2.0") is None


# --------------------------------------------------------------------------- installation
@pytest.mark.parametrize("fmt", ["zip", "tar"])
def test_apply_update_keeps_user_data(tmp_path, fmt):
    root = make_install(tmp_path / "app", extra_code={"ancien_module.py": "x = 1\n"})
    files = release_files()
    archive = (make_zip(tmp_path / "maj.zip", files) if fmt == "zip"
               else make_tar(tmp_path / "maj.tar.gz", files))

    result = updater.apply_update(archive, root, platform="win32")

    assert (result.old_version, result.new_version, result.needs_install) == ("0.1.1", "0.2.0", False)
    assert updater.read_version(root) == "0.2.0"
    assert (root / "saumon_tts" / "gui.py").read_text(encoding="utf-8") == "NOUVEAU = True\n"
    assert (root / "saumon_tts" / "updater.py").exists()
    assert (root / "upgrade.bat").exists() and (root / "scripts" / "detect-gpu.ps1").exists()
    assert not (root / "saumon_tts" / "ancien_module.py").exists()  # supprimé de la nouvelle version
    assert not (root / "saumon_tts" / "__pycache__").exists()
    assert not list(root.rglob("*.maj-tmp"))
    assert_user_data_kept(root)


def test_archive_never_overwrites_protected_files(tmp_path):
    root = make_install(tmp_path / "app")
    files = release_files()
    files["config.json"] = "{}"
    files["config/config.json"] = "{}"
    files["config/voices/lea/sample_0.wav"] = "pirate"
    files["data/voices/saumon/voice.json"] = "{}"
    files["python/python.exe"] = "pirate"
    updater.apply_update(make_zip(tmp_path / "maj.zip", files), root, platform="win32")
    assert_user_data_kept(root)


@pytest.mark.parametrize("platform, changed, expected", [
    ("win32", "requirements", True),
    ("win32", "install.bat", True),
    ("linux", "install.bat", False),   # sous Linux, seul install.sh compte
    ("win32", None, False),
])
def test_needs_install_when_dependencies_change(tmp_path, platform, changed, expected):
    root = make_install(tmp_path / "app")
    files = release_files(
        requirements="numpy\nnouveau-paquet\n" if changed == "requirements" else "numpy\n",
        install_bat="@echo off\nrem torch 2.9\n" if changed == "install.bat" else "@echo off\n",
    )
    result = updater.apply_update(make_zip(tmp_path / "maj.zip", files), root, platform=platform)
    assert result.needs_install is expected


def test_invalid_archive_changes_nothing(tmp_path):
    root = make_install(tmp_path / "app")
    archive = make_zip(tmp_path / "maj.zip", {"LISEZMOI.txt": "rien"})
    with pytest.raises(updater.UpdateError, match="introuvable"):
        updater.apply_update(archive, root, platform="win32")
    assert (root / "saumon_tts" / "gui.py").read_text(encoding="utf-8") == "ANCIEN = True\n"
    assert_user_data_kept(root)


def test_zip_with_dangerous_path_is_refused(tmp_path):
    root = make_install(tmp_path / "app")
    archive = tmp_path / "maj.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name, text in release_files().items():
            z.writestr(name, text)
        z.writestr("../evade.txt", "x")
    with pytest.raises(updater.UpdateError, match="suspect"):
        updater.apply_update(archive, root, platform="win32")
    assert not (tmp_path / "evade.txt").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="droits Unix")
def test_tar_keeps_scripts_executable(tmp_path):
    root = make_install(tmp_path / "app")
    updater.apply_update(make_tar(tmp_path / "maj.tar.gz", release_files()), root, platform="linux")
    assert os.access(root / "install.sh", os.X_OK)


# --------------------------------------------------------------------------- téléchargement
def fake_downloads(monkeypatch, payloads: dict):
    def fake_download(url, dest, progress=None):
        Path(dest).write_bytes(payloads[url])
        if progress:
            progress(len(payloads[url]), len(payloads[url]))
        return Path(dest)

    monkeypatch.setattr(updater, "download", fake_download)


def test_download_and_apply_checks_sha256(tmp_path, monkeypatch):
    root = make_install(tmp_path / "app")
    archive = make_zip(tmp_path / "maj.zip", release_files())
    data = archive.read_bytes()
    info = updater.ReleaseInfo("0.2.0", "v0.2.0", "page", "Saumon-TTS-v0.2.0-windows.zip", "u:zip", "u:sums")
    monkeypatch.setattr(updater, "apply_update", lambda a, r: updater.UpdateResult("0.1.1", "0.2.0", False))

    fake_downloads(monkeypatch, {"u:zip": data, "u:sums": b"0000  Saumon-TTS-v0.2.0-windows.zip\n"})
    with pytest.raises(updater.UpdateError, match="corrompu"):
        updater.download_and_apply(info, root)

    good = f"{updater.sha256(archive)}  Saumon-TTS-v0.2.0-windows.zip\n".encode()
    fake_downloads(monkeypatch, {"u:zip": data, "u:sums": good})
    seen = []
    assert updater.download_and_apply(info, root, progress=lambda d, t: seen.append(d)).new_version == "0.2.0"
    assert seen


def test_git_checkout_is_never_updated(tmp_path, monkeypatch):
    root = make_install(tmp_path / "app")
    (root / ".git").mkdir()
    info = updater.ReleaseInfo("0.2.0", "v0.2.0", "page", "a.zip", "u:zip", None)
    monkeypatch.setattr(updater, "download", lambda *a, **k: pytest.fail("ne doit rien télécharger"))
    with pytest.raises(updater.UpdateError, match="git pull"):
        updater.download_and_apply(info, root)


# --------------------------------------------------------------------------- ligne de commande
def test_cli_up_to_date(monkeypatch, capsys):
    monkeypatch.setattr(updater, "is_dev_checkout", lambda *a: False)
    monkeypatch.setattr(updater, "check_for_update", lambda: None)
    assert updater.main([]) == 0
    assert "dernière version" in capsys.readouterr().out


def test_cli_needs_install_exit_code(monkeypatch, capsys):
    info = updater.ReleaseInfo("0.2.0", "v0.2.0", "page", "a.zip", "u", None)
    monkeypatch.setattr(updater, "is_dev_checkout", lambda *a: False)
    monkeypatch.setattr(updater, "check_for_update", lambda: info)
    monkeypatch.setattr(updater, "download_and_apply",
                        lambda i, progress=None: updater.UpdateResult("0.1.1", "0.2.0", True))
    assert updater.main([]) == updater.EXIT_NEEDS_INSTALL
    assert "0.1.1 -> 0.2.0" in capsys.readouterr().out
    assert updater.main(["--check"]) == 0


def test_cli_reports_errors(monkeypatch, capsys):
    def boom():
        raise updater.UpdateError("Impossible de joindre GitHub (hors ligne).")

    monkeypatch.setattr(updater, "is_dev_checkout", lambda *a: False)
    monkeypatch.setattr(updater, "check_for_update", boom)
    assert updater.main([]) == 1
    assert "hors ligne" in capsys.readouterr().out


# --------------------------------------------------------------------------- scripts et paquets
def test_upgrade_scripts_exist_and_call_updater():
    bat = (ROOT / "upgrade.bat").read_bytes()
    assert b"\r\n" in bat and b"-m saumon_tts.updater" in bat and b"install.bat" in bat
    sh = (ROOT / "upgrade.sh").read_text(encoding="utf-8")
    assert "-m saumon_tts.updater" in sh and "install.sh" in sh
    # Le script entier est lu avant exécution : il peut être remplacé pendant la mise à jour
    assert sh.rstrip().endswith('main "$@"')


def test_release_ships_upgrade_scripts():
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "upgrade.bat" in release and "upgrade.sh" in release


def test_release_package_does_not_contain_user_data():
    """Les paquets ne doivent jamais contenir ce que la mise à jour doit conserver."""
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    copied = " ".join(line for line in release.splitlines() if line.strip().startswith("cp "))
    for name in ("data", "config.json", "python"):
        assert f" {name} " not in f" {copied} "


def _bash():
    path = shutil.which("bash")
    if not path or (sys.platform == "win32" and "system32" in path.lower()):
        return None
    return path


@pytest.mark.skipif(_bash() is None, reason="bash absent")
def test_upgrade_sh_without_python(tmp_path):
    shutil.copy(ROOT / "upgrade.sh", tmp_path / "upgrade.sh")
    out = subprocess.run([_bash(), str(tmp_path / "upgrade.sh")], capture_output=True, text=True, timeout=30)
    assert out.returncode == 1 and "install.sh" in out.stdout
