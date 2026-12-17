"""Chargement audio de (presque) n'importe quel fichier, sans rien installer à part. Écriture en MP3.

1. soundfile (libsndfile) : wav, flac, ogg/vorbis, opus, mp3, aiff... rapide.
2. ffmpeg embarqué (paquet imageio-ffmpeg) : tout le reste, y compris m4a/aac,
   wma, webm, et la piste audio des vidéos (mp4, mkv, mov, avi...).
3. librosa/audioread en dernier recours.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import numpy as np

from .i18n import tr

# Extensions proposées dans la fenêtre de choix de fichiers.
AUDIO_EXTENSIONS = (
    "mp3", "wav", "flac", "ogg", "oga", "opus", "m4a", "aac", "wma", "aiff", "aif",
    "alac", "ac3", "amr", "mka", "weba", "caf", "au", "mp2",
)
VIDEO_EXTENSIONS = ("mp4", "mkv", "mov", "avi", "webm", "flv", "wmv", "m4v", "3gp", "ts", "mpg", "mpeg")


def ffmpeg_exe() -> str | None:
    """Chemin du ffmpeg fourni par imageio-ffmpeg (ou celui du système)."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil

        return shutil.which("ffmpeg")


def _decode_with_ffmpeg(path: str, sr: int) -> np.ndarray:
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg indisponible")
    cmd = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
           "-vn", "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.run(cmd, capture_output=True, creationflags=flags, timeout=600)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        if "matches no streams" in err:
            raise ValueError(tr("Aucune piste audio dans : {file}", file=Path(path).name))
        raise RuntimeError(err or f"ffmpeg a échoué (code {proc.returncode})")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise ValueError(tr("Aucun son dans : {file}", file=Path(path).name))
    return audio.copy()


def load_mono(path: str, target_sr: int) -> np.ndarray:
    """Retourne un signal float32 mono, rééchantillonné à target_sr."""
    import librosa

    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        audio = data.mean(axis=1)
        if audio.size == 0:
            raise ValueError("vide")
    except Exception:
        try:
            # ffmpeg rééchantillonne et mixe en mono lui-même
            return np.ascontiguousarray(_decode_with_ffmpeg(path, target_sr), dtype=np.float32)
        except ValueError:
            raise
        except Exception:
            pass
        try:
            audio, sr = librosa.load(str(path), sr=None, mono=True)
        except Exception as exc:
            # Sous Windows, le repli audioread peut lever un EOFError sans message.
            raise ValueError(tr("Fichier audio illisible : {file}", file=Path(path).name)) from exc
        audio = audio.astype(np.float32)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return np.ascontiguousarray(audio, dtype=np.float32)


def save_mp3(path: str | Path, audio: np.ndarray, sr: int) -> None:
    """Enregistre un signal mono en MP3 (192 kbit/s), avec le libsndfile déjà fourni par soundfile."""
    import soundfile as sf

    # Encodé en mémoire d'abord : un encodage raté ne touche pas au fichier existant, et un fichier
    # bloqué donne une PermissionError claire au lieu de l'erreur vague de libsndfile.
    out = io.BytesIO()
    sf.write(out, np.clip(audio, -1, 1), sr, format="MP3", bitrate_mode="CONSTANT", compression_level=0.4)
    Path(path).write_bytes(out.getvalue())


def prepare_sample(src: str, dst: str, sr: int = 24000, max_seconds: float = 180.0) -> float:
    """Convertit un extrait (mp3...) en wav propre pour le clonage. Retourne la durée en s."""
    import librosa
    import soundfile as sf

    audio = load_mono(src, sr)
    audio, _ = librosa.effects.trim(audio, top_db=35)
    audio = audio[: int(sr * max_seconds)]
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 0:
        audio = audio / peak * 0.9
    sf.write(str(dst), audio, sr, subtype="PCM_16")
    return len(audio) / sr
