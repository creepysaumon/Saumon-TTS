"""Formats d'entrée pour créer une voix : audio et vidéo, via soundfile ou ffmpeg embarqué."""

import subprocess

import numpy as np
import pytest

from saumon_tts import audio_io
from saumon_tts.audio_io import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, ffmpeg_exe, load_mono

FFMPEG = ffmpeg_exe()
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg (imageio-ffmpeg) non installé")


def encode(src, dst, *args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(src), *args, str(dst)], check=True)
    return dst


@pytest.fixture
def source_wav(audio_factory):
    return audio_factory("source.wav", seconds=3.0)


# extension -> options d'encodage ffmpeg
FORMATS = {
    "m4a": ["-c:a", "aac"],
    "aac": ["-c:a", "aac"],
    "opus": ["-c:a", "libopus"],
    "wma": ["-c:a", "wmav2"],
    "aiff": [],
    "ac3": ["-c:a", "ac3"],
    "mka": ["-c:a", "flac"],
    "webm": ["-c:a", "libopus"],
    "mp2": ["-c:a", "mp2"],
}


def test_extension_lists():
    for ext in ("mp3", "wav", "ogg", "flac", "opus", "m4a", "aac", "wma"):
        assert ext in AUDIO_EXTENSIONS
    for ext in ("mp4", "mkv", "mov", "webm", "avi"):
        assert ext in VIDEO_EXTENSIONS


def test_ffmpeg_is_bundled():
    assert FFMPEG, "imageio-ffmpeg doit fournir ffmpeg (requirements.txt)"


@needs_ffmpeg
@pytest.mark.parametrize("ext", list(FORMATS))
def test_audio_formats(tmp_path, source_wav, ext):
    path = encode(source_wav, tmp_path / f"voix.{ext}", *FORMATS[ext])
    audio = load_mono(str(path), 22050)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert abs(len(audio) / 22050 - 3.0) < 0.15
    assert np.abs(audio).max() > 0.1


@needs_ffmpeg
@pytest.mark.parametrize("ext,vcodec", [("mp4", "libx264"), ("mkv", "libx264"), ("mov", "libx264"),
                                       ("webm", "libvpx-vp9"), ("avi", "mpeg4")])
def test_video_files_use_audio_track(tmp_path, source_wav, ext, vcodec):
    dst = tmp_path / f"clip.{ext}"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=3",
                    "-i", str(source_wav), "-c:v", vcodec, "-shortest", str(dst)], check=True)
    audio = load_mono(str(dst), 22050)
    assert abs(len(audio) / 22050 - 3.0) < 0.3
    assert np.abs(audio).max() > 0.1


@needs_ffmpeg
def test_video_without_audio(tmp_path):
    dst = tmp_path / "muet.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=1",
                    "-c:v", "libx264", str(dst)], check=True)
    with pytest.raises(ValueError, match="Aucune piste audio"):
        load_mono(str(dst), 22050)


@needs_ffmpeg
def test_wrong_extension_still_works(tmp_path, source_wav):
    # un fichier m4a renommé en .mp3 : soundfile échoue, ffmpeg le lit quand même
    path = encode(source_wav, tmp_path / "faux.m4a", "-c:a", "aac")
    renamed = path.rename(tmp_path / "faux.mp3")
    assert len(load_mono(str(renamed), 16000)) > 16000 * 2.5


@needs_ffmpeg
def test_path_with_spaces_and_accents(tmp_path, source_wav):
    folder = tmp_path / "Mes extraits à moi"
    folder.mkdir()
    path = encode(source_wav, folder / "Extrait n°1 (été).M4A", "-c:a", "aac", "-f", "ipod")
    assert len(load_mono(str(path), 22050)) > 0


@needs_ffmpeg
def test_create_voice_from_video(library, tmp_path, source_wav):
    clip = tmp_path / "interview.mp4"
    long_wav = tmp_path / "long.wav"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-stream_loop", "3", "-i", str(source_wav), str(long_wav)], check=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=12",
                    "-i", str(long_wav), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(clip)], check=True)
    v = library.create("Interview", [str(clip)], "fr", consent=True)
    assert v.duration > 10 and (v.folder / "sample_01.wav").exists()


def test_text_file_is_unreadable(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("pas du son")
    with pytest.raises(ValueError, match="illisible"):
        load_mono(str(bad), 22050)


def test_without_ffmpeg_common_formats_still_work(monkeypatch, audio_factory):
    monkeypatch.setattr(audio_io, "ffmpeg_exe", lambda: None)
    for name in ("a.wav", "a.flac", "a.ogg", "a.mp3"):
        assert len(load_mono(str(audio_factory(name, seconds=1)), 22050)) > 0
