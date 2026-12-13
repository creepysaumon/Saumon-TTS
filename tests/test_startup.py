"""Échec au lancement : l'utilisateur voit un message, et le journal garde le détail."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from saumon_tts import i18n, paths, startup

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def shown(monkeypatch, tmp_path):
    texts = []
    monkeypatch.setattr(startup, "_show", texts.append)
    monkeypatch.delenv("SAUMON_TTS_NO_DIALOG", raising=False)
    monkeypatch.setattr(paths, "LOG_PATH", tmp_path / "saumon-tts.log")
    yield texts
    i18n.set_language("fr")


def failure(exc):
    try:
        raise exc
    except Exception as caught:
        return caught


def test_missing_component_points_to_the_installer(shown, tmp_path):
    startup.report_failure(failure(ImportError("No module named 'PySide6'")))
    (text,) = shown
    assert "install." in text and "PySide6" in text and str(tmp_path / "saumon-tts.log") in text
    assert "Traceback" in (tmp_path / "saumon-tts.log").read_text(encoding="utf-8")


def test_other_errors_and_system_language(shown, monkeypatch):
    monkeypatch.setenv("SAUMON_TTS_LANG", "en")
    startup.report_failure(failure(RuntimeError("boum")))
    assert "could not start" in shown[0] and "boum" in shown[0] and "install." not in shown[0]


def test_log_falls_back_when_data_is_not_writable(shown, monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "LOG_PATH", tmp_path / "absent" / "saumon-tts.log")
    monkeypatch.setattr(startup.tempfile, "gettempdir", lambda: str(tmp_path))
    startup.report_failure(failure(OSError("disque plein")))
    assert "disque plein" in (tmp_path / "saumon-tts.log").read_text(encoding="utf-8")


def test_never_raises(shown, monkeypatch):
    def broken(*args):
        raise RuntimeError("affichage impossible")

    monkeypatch.setattr(startup, "_message", broken)
    monkeypatch.setattr(startup, "_show", broken)
    startup.report_failure(failure(ValueError("x")))


def test_real_launch_with_a_broken_component(tmp_path):
    """Le vrai main.py, avec une dépendance qui ne s'importe pas."""
    (tmp_path / "casse").mkdir()
    (tmp_path / "casse" / "PySide6.py").write_text("raise ImportError('DLL bloquée')", encoding="utf-8")
    env = {**os.environ, "SAUMON_TTS_HOME": str(tmp_path), "SAUMON_TTS_NO_DIALOG": "1", "PYTHONIOENCODING": "utf-8"}
    code = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); sys.argv = [sys.argv[2]]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "casse"), str(ROOT / "main.py")],
                         capture_output=True, text=True, encoding="utf-8", env=env, timeout=60)
    assert out.returncode == 1 and "DLL bloquée" in out.stderr
    assert "DLL bloquée" in (tmp_path / "data" / "saumon-tts.log").read_text(encoding="utf-8")
