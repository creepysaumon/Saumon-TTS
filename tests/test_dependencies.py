"""Versions figées : une installation faite dans six mois doit donner la même application."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREE = {"certifi": ">=", "PySide6": "<="}  # raisons dans requirements.txt


def test_every_dependency_has_a_fixed_version():
    for name in ("requirements.txt", "requirements-modele.txt", "requirements-dev.txt"):
        lines = [line.strip() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()]
        for line in (x for x in lines if x and not x.startswith("#")):
            package = re.match(r"[\w.-]+", line)[0]
            assert FREE.get(package, "==") in line, f"{name} : {line}"


def test_same_torch_everywhere():
    """La version de PyTorch est écrite à plusieurs endroits : ils doivent changer ensemble."""
    names = ("saumon_tts/windows_recipe.py", "install.sh", ".github/workflows/ci.yml", "requirements.txt")
    found = {name: set(re.findall(r"torch==([\d.]+)", (ROOT / name).read_text(encoding="utf-8", errors="replace")))
             for name in names}
    assert all("2.8.0" in versions and versions <= {"2.8.0", "2.9.1"} for versions in found.values()), found
