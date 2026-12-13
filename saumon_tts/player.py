"""File d'attente : synthèse dans un thread, lecture audio dans un autre."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

import numpy as np

from .commands import TTSRequest
from .engine import SAMPLE_RATE, Cancelled, TTSEngine
from .errors import explain
from .i18n import tr
from .styles import describe
from .voices import VoiceLibrary

log = logging.getLogger(__name__)


def list_output_devices() -> list[tuple[int, str]]:
    import sounddevice as sd

    devices = []
    hostapis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            api = hostapis[dev["hostapi"]]["name"]
            devices.append((idx, f"{dev['name']} ({api})"))
    return devices


def _label(req: TTSRequest) -> str:
    extra = describe(req.styles)
    return f"{req.voice}, {extra}" if extra else req.voice


class _Job:
    """Un message accepté, de son arrivée dans la file à la fin de sa lecture."""

    def __init__(self, req: TTSRequest):
        self.req = req
        self.audio: np.ndarray | None = None
        self.skipped = threading.Event()


class SpeechQueue:
    def __init__(
        self,
        engine: TTSEngine,
        library: VoiceLibrary,
        get_config: Callable[[], dict],
        on_event: Callable[[str, str], None],
    ):
        self.engine = engine
        self.library = library
        self.get_config = get_config
        self.on_event = on_event  # (type, texte) : "info" | "speaking" | "idle" | "error"
        self._requests: queue.Queue[_Job] = queue.Queue()
        self._audio: queue.Queue[_Job] = queue.Queue(maxsize=2)
        self._jobs: list[_Job] = []  # tous les messages pas encore finis, dans l'ordre
        self._sd = None  # module sounddevice
        self._paused = threading.Event()
        self._lock = threading.Lock()  # plusieurs chats (Twitch, TikTok...) ajoutent en même temps
        threading.Thread(target=self._synth_loop, name="tts-synth", daemon=True).start()
        threading.Thread(target=self._play_loop, name="tts-play", daemon=True).start()

    # --- API ---
    def pending(self) -> int:
        return self._requests.qsize() + self._audio.qsize()

    def add(self, req: TTSRequest) -> bool:
        max_queue = int(self.get_config()["tts"].get("max_queue", 10))
        with self._lock:
            full = max_queue > 0 and self.pending() >= max_queue
            if not full:
                job = _Job(req)
                self._jobs.append(job)
                self._requests.put(job)
        if full:
            self.on_event("info", tr("File pleine, message de {user} ignoré", user=req.display_name))
            return False
        self.on_event("info", tr("En file ({voice}) {user} : {text}", voice=_label(req), user=req.display_name, text=req.text))
        return True

    def skip(self) -> None:
        """Passe le message en cours : celui qu'on entend, sinon celui qui se prépare."""
        with self._lock:
            for job in self._jobs:
                if not job.skipped.is_set():
                    job.skipped.set()
                    return

    def clear(self) -> None:
        with self._lock:
            for job in self._jobs:
                job.skipped.set()
            for q in (self._requests, self._audio):
                while True:
                    try:
                        self._jobs.remove(q.get_nowait())
                    except queue.Empty:
                        break
        self.on_event("info", tr("File vidée"))

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    # --- threads ---
    # Ces deux boucles ne doivent jamais s'arrêter : l'appli resterait muette jusqu'à sa
    # relance. Tout ce qui peut échouer pour un message est donc dans _prepare et _play.
    def _finish(self, job: _Job) -> None:
        with self._lock:
            if job in self._jobs:
                self._jobs.remove(job)

    def _tell(self, kind: str, text: str) -> None:
        try:
            self.on_event(kind, text)
        except Exception:  # fenêtre en cours de fermeture, par exemple
            log.exception("Événement perdu")

    def _synth_loop(self) -> None:
        while True:
            job = self._requests.get()
            try:
                ready = not job.skipped.is_set() and self._prepare(job)
            except Cancelled:
                ready = False
            except Exception as exc:
                log.exception("Synthèse impossible")
                self._tell("error", tr("Synthèse impossible : {error}", error=explain(exc)))
                ready = False
            if ready and not job.skipped.is_set():
                self._audio.put(job)
            else:
                self._finish(job)

    def _prepare(self, job: _Job) -> bool:
        req = job.req
        voice = self.library.get(req.voice)
        if voice is None:
            self._tell("error", tr("Voix introuvable : {name}", name=req.voice))
            return False
        audio_cfg = self.get_config()["audio"]
        job.audio = self.engine.synthesize(
            req.text,
            voice,
            speed=float(audio_cfg.get("speed", 1.0)),
            temperature=float(audio_cfg.get("temperature", 0.8)),
            get_voice=self.library.get,
            cancelled=job.skipped.is_set,
        )
        return True

    def _play_loop(self) -> None:
        try:
            self._sound()
        except Exception:  # nouvel essai, avec un message d'erreur, à la première lecture
            log.exception("Système audio indisponible")
        while True:
            job = self._audio.get()
            while self._paused.is_set() and not job.skipped.is_set():
                time.sleep(0.2)
            if not job.skipped.is_set():
                self._tell("speaking", f"{job.req.display_name} ({_label(job.req)}) : {job.req.text}")
                try:
                    self._play(job)
                except Exception as exc:
                    log.exception("Lecture impossible")
                    self._tell("error", tr("Lecture audio impossible : {error}", error=explain(exc)))
                self._tell("idle", "")
            self._finish(job)

    def _sound(self):
        if self._sd is None:
            import sounddevice

            self._sd = sounddevice
        return self._sd

    def _play(self, job: _Job) -> None:
        sd = self._sound()
        audio_cfg = self.get_config()["audio"]
        volume = max(0.0, min(1.5, float(audio_cfg.get("volume", 0.9))))
        sd.play(np.clip(job.audio * volume, -1, 1), SAMPLE_RATE, device=audio_cfg.get("output_device"))
        stream = sd.get_stream()
        while stream.active:
            if job.skipped.wait(0.05):
                sd.stop()
                break
