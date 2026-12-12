"""File d'attente : synthèse dans un thread, lecture audio dans un autre."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

import numpy as np

from .commands import TTSRequest
from .engine import SAMPLE_RATE, TTSEngine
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
        self._requests: queue.Queue[TTSRequest | None] = queue.Queue()
        self._audio: queue.Queue[tuple[int, TTSRequest, np.ndarray] | None] = queue.Queue(maxsize=2)
        self._skip = threading.Event()
        self._generation = 0
        self._paused = threading.Event()
        self._add_lock = threading.Lock()  # plusieurs chats (Twitch, TikTok...) ajoutent en même temps
        threading.Thread(target=self._synth_loop, name="tts-synth", daemon=True).start()
        threading.Thread(target=self._play_loop, name="tts-play", daemon=True).start()

    # --- API ---
    def pending(self) -> int:
        return self._requests.qsize() + self._audio.qsize()

    def add(self, req: TTSRequest) -> bool:
        max_queue = int(self.get_config()["tts"].get("max_queue", 10))
        with self._add_lock:
            if max_queue > 0 and self.pending() >= max_queue:
                self.on_event("info", tr("File pleine, message de {user} ignoré", user=req.display_name))
                return False
            self._requests.put(req)
        self.on_event("info", tr("En file ({voice}) {user} : {text}", voice=_label(req), user=req.display_name, text=req.text))
        return True

    def skip(self) -> None:
        self._skip.set()

    def clear(self) -> None:
        self._generation += 1
        for q in (self._requests, self._audio):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        self.skip()
        self.on_event("info", tr("File vidée"))

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    # --- threads ---
    def _synth_loop(self) -> None:
        while True:
            req = self._requests.get()
            if req is None:
                return
            gen = self._generation
            voice = self.library.get(req.voice)
            if voice is None:
                self.on_event("error", tr("Voix introuvable : {name}", name=req.voice))
                continue
            audio_cfg = self.get_config()["audio"]
            try:
                audio = self.engine.synthesize(
                    req.text,
                    voice,
                    speed=float(audio_cfg.get("speed", 1.0)),
                    temperature=float(audio_cfg.get("temperature", 0.8)),
                    expressiveness=float(audio_cfg.get("expressiveness", 0.5)),
                    get_voice=self.library.get,
                )
            except Exception as exc:
                log.exception("Synthèse impossible")
                self.on_event("error", tr("Synthèse impossible : {error}", error=exc))
                continue
            if gen == self._generation:
                self._audio.put((gen, req, audio))

    def _play_loop(self) -> None:
        import sounddevice as sd

        while True:
            item = self._audio.get()
            if item is None:
                return
            while self._paused.is_set():
                time.sleep(0.2)
            gen, req, audio = item
            if gen != self._generation:  # la file a été vidée entre-temps
                continue
            audio_cfg = self.get_config()["audio"]
            volume = max(0.0, min(1.5, float(audio_cfg.get("volume", 0.9))))
            device = audio_cfg.get("output_device")
            self._skip.clear()
            self.on_event("speaking", f"{req.display_name} ({_label(req)}) : {req.text}")
            try:
                sd.play(np.clip(audio * volume, -1, 1), SAMPLE_RATE, device=device)
                stream = sd.get_stream()
                while stream.active:
                    if self._skip.wait(0.05):
                        sd.stop()
                        break
            except Exception as exc:
                log.exception("Lecture impossible")
                self.on_event("error", tr("Lecture audio impossible : {error}", error=exc))
            self.on_event("idle", "")
