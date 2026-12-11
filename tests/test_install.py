"""Détection de la carte graphique par les installateurs (variante de PyTorch à installer)."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    # (cartes vues par le système, nom lspci équivalent, variante attendue)
    (["NVIDIA GeForce RTX 4070"], "NVIDIA Corporation AD104 [GeForce RTX 4070]", "cuda"),
    (["Intel(R) UHD Graphics 770", "NVIDIA GeForce RTX 3060"], "NVIDIA Corporation GA106 [GeForce RTX 3060]", "cuda"),
    (["AMD Radeon RX 7900 XTX"], "Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XT/7900 XTX]", "rocm"),
    (["AMD Radeon RX 9070 XT"], "Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon RX 9070/9070 XT]", "rocm"),
    (["Intel(R) Arc(TM) A770 Graphics"], "Intel Corporation DG2 [Arc A770]", "xpu"),
    (["Intel(R) Arc(TM) Graphics"], "Intel Corporation Meteor Lake-P [Intel Arc Graphics]", "xpu"),
    (["Intel(R) UHD Graphics 620"], "Intel Corporation UHD Graphics 620", "cpu"),
    (["AMD Radeon(TM) Graphics"], "Advanced Micro Devices, Inc. [AMD/ATI] Rembrandt [Radeon 680M]", "cpu"),
    ([], "", "cpu"),
]


# --------------------------------------------------------------------------- Windows (install.bat)
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="PowerShell Windows")


def run_ps(names, forced=None):
    env = {k: v for k, v in os.environ.items() if k != "SAUMON_TORCH"}
    if forced:
        env["SAUMON_TORCH"] = forced
    out = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(ROOT / "scripts" / "detect-gpu.ps1"), "-Names", ";".join(names)],
        capture_output=True, text=True, env=env, timeout=60, check=True,
    ).stdout.strip()
    kind, _, name = out.partition("|")
    return kind, name


@windows_only
@pytest.mark.parametrize("names, _lspci, expected", CASES)
def test_windows_detection(names, _lspci, expected):
    assert run_ps(names)[0] == expected


@windows_only
@pytest.mark.parametrize("names, expected", [
    (["AMD Radeon RX 7600"], "cpu"),        # pas dans PyTorch ROCm pour Windows
    (["AMD Radeon RX 6800 XT"], "cpu"),
    (["AMD Radeon PRO W7900"], "rocm"),
    (["AMD Radeon AI PRO R9700"], "rocm"),
    (["AMD Radeon RX 7800 XT"], "rocm"),
])
def test_windows_amd_models(names, expected):
    assert run_ps(names)[0] == expected


@windows_only
def test_windows_detection_gives_card_name():
    assert run_ps(["AMD Radeon RX 7900 XTX"]) == ("rocm", "AMD Radeon RX 7900 XTX")


@windows_only
def test_windows_forced_choice():
    assert run_ps(["NVIDIA GeForce RTX 4070"], forced="cpu")[0] == "cpu"


def test_install_bat_uses_detection_and_python_312_for_amd():
    bat = (ROOT / "install.bat").read_text(encoding="utf-8")
    assert "detect-gpu.ps1" in bat
    assert re.search(r'"%GPU_KIND%"=="rocm" \(\s+set "PYVER=3\.12\.', bat)
    assert "cp312-cp312-win_amd64" in bat
    for index in ("whl/cu128", "whl/xpu", "whl/cpu"):
        assert index in bat


# --------------------------------------------------------------------------- Linux (install.sh)
def _bash():
    path = shutil.which("bash")
    if not path or (sys.platform == "win32" and "system32" in path.lower()):
        return None  # pas de bash, ou celui de WSL
    return path


def run_detect_gpu(lspci: str, nvidia: bool = False, forced: str | None = None) -> str:
    script = (ROOT / "install.sh").read_text(encoding="utf-8")
    func = re.search(r"^detect_gpu\(\) \{.*?^\}$", script, re.S | re.M).group(0)
    prelude = (
        f'command() {{ if [ "$2" = nvidia-smi ]; then return {0 if nvidia else 1}; fi; '
        f'if [ "$2" = lspci ]; then return 0; fi; builtin command "$@"; }}\n'
        "lspci() { printf '%s\\n' \"$FAKE_LSPCI\"; }\n"
    )
    env = {**os.environ, "FAKE_LSPCI": f"03:00.0 VGA compatible controller: {lspci}" if lspci else ""}
    env.pop("SAUMON_TORCH", None)
    if forced:
        env["SAUMON_TORCH"] = forced
    out = subprocess.run([_bash(), "-c", prelude + func + "\ndetect_gpu"],
                         capture_output=True, text=True, env=env, timeout=30, check=True)
    return out.stdout.strip()


bash_needed = pytest.mark.skipif(_bash() is None, reason="bash absent")


@bash_needed
@pytest.mark.parametrize("_names, lspci, expected", CASES)
def test_linux_detection(_names, lspci, expected):
    nvidia = expected == "cuda"
    assert run_detect_gpu(lspci, nvidia=nvidia) == expected


@bash_needed
def test_linux_forced_choice():
    assert run_detect_gpu("Intel Corporation DG2 [Arc A770]", forced="cpu") == "cpu"
    assert run_detect_gpu("", forced="rocm") == "rocm"


def test_release_ships_gpu_detection_script():
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert 'cp -r scripts "$WIN"/' in release


def test_install_bat_downloads_with_windows_tools():
    """curl.exe / tar.exe plutôt que des téléchargements PowerShell (moins de faux positifs antivirus)."""
    bat = (ROOT / "install.bat").read_text(encoding="utf-8")
    assert "Invoke-WebRequest" not in bat and "Expand-Archive" not in bat
    assert "curl.exe" in bat and "tar.exe" in bat
    # L'exécution sans restriction n'est utilisée que pour le script local de détection du GPU
    bypass = [line for line in bat.splitlines() if "Bypass" in line]
    assert bypass and all("detect-gpu.ps1" in line for line in bypass)
