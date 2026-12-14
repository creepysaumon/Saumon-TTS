"""File d'attente : synthèse dans un thread, lecture audio dans un autre."""

from __future__ import annotations

import logging
import queue
import re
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

STUCK_SECONDS = 15  # lecture bien plus longue que son texte : la sortie ne répond plus


def list_output_devices() -> list[tuple[int, str]]:
    import sounddevice as sd

    devices = []
    hostapis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            api = hostapis[dev["hostapi"]]["name"]
            devices.append((idx, f"{dev['name']} ({api})"))
    return devices


def find_output(saved: str | int | None, devices: list[tuple[int, str]]) -> tuple[int, str] | None:
    """La sortie enregistrée, retrouvée par son nom : les numéros changent quand on branche un appareil.

    Accepte aussi un ancien réglage (numéro) et un nom écrit à la main, en entier ou en partie.
    """
    if isinstance(saved, int):
        return next((d for d in devices if d[0] == saved), None)
    wanted = " ".join((saved or "").split()).casefold()
    if not wanted:
        return None
    names = [(d, " ".join(d[1].split()).casefold()) for d in devices]
    for same in (lambda n: n == wanted, lambda n: n.rpartition(" (")[0] == wanted):
        for device, name in names:
            if same(name):
                return device
    if re.search(r"\((mme|windows|core audio|alsa|jack|oss|pulse|asio)[^()]*\)$", wanted):
        return None  # nom complet d'un appareil débranché : surtout pas un autre qui lui ressemble
    return next((device for device, name in names if wanted in name), None)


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
        self._sound_lock = threading.Lock()  # tenu pendant une lecture
        self._missing: str | int | None = None  # sortie introuvable déjà signalée
        self._paused = threading.Event()
        self._lock = threading.Lock()  # plusieurs chats (Twitch, TikTok...) ajoutent en même temps
        self._closed = False
        threading.Thread(target=self._synth_loop, name="tts-synth", daemon=True).start()
        threading.Thread(target=self._play_loop, name="tts-play", daemon=True).start()

    # --- API ---
    def pending(self) -> int:
        return self._requests.qsize() + self._audio.qsize()

    def add(self, req: TTSRequest) -> bool:
        if self._closed:
            return False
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
        self._abandon_all()
        self.on_event("info", tr("File vidée"))

    def shutdown(self) -> None:
        """Fermeture de l'appli : tout est abandonné sans annonce. La phrase en synthèse s'arrête
        au morceau suivant, la lecture est coupée dans les 50 ms, plus rien n'est accepté."""
        self._closed = True
        self._abandon_all()

    def _abandon_all(self) -> None:
        with self._lock:
            for job in self._jobs:
                job.skipped.set()
            for q in (self._requests, self._audio):
                while True:
                    try:
                        self._jobs.remove(q.get_nowait())
                    except queue.Empty:
                        break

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

    def refresh_outputs(self) -> bool:
        """Relit les sorties audio du système, qui ne sont sinon lues qu'au lancement.
        Faux pendant une lecture : elle serait coupée."""
        if not self._sound_lock.acquire(blocking=False):
            return False
        try:
            self._restart_sound()
            return True
        finally:
            self._sound_lock.release()

    def _restart_sound(self) -> None:
        sd = self._sound()
        sd.stop()
        if hasattr(sd, "_terminate"):  # fonctions internes : absentes un jour, on garde l'ancienne liste
            sd._terminate()
            sd._initialize()

    def _output(self, saved: str | int | None) -> int | None:
        """Numéro actuel de la sortie choisie. Débranchée : celle du système, en le disant une fois."""
        if saved is None or saved == "":
            return None
        found = find_output(saved, list_output_devices())
        if found is None:
            self._restart_sound()  # peut-être rebranchée depuis le lancement
            found = find_output(saved, list_output_devices())
        if found is None:
            if self._missing != saved:
                self._tell("error", tr("Sortie audio « {name} » introuvable : lecture sur la sortie du système.",
                                       name=saved))
            self._missing = saved
            return None
        self._missing = None
        return found[0]

    def _play(self, job: _Job) -> None:
        with self._sound_lock:
            sd = self._sound()
            audio_cfg = self.get_config()["audio"]
            volume = max(0.0, min(1.5, float(audio_cfg.get("volume", 0.9))))
            audio = np.clip(job.audio * volume, -1, 1)
            try:
                sd.play(audio, SAMPLE_RATE, device=self._output(audio_cfg.get("output_device")))
            except Exception as exc:  # appareil débranché depuis la dernière lecture
                log.warning("Sortie audio : %s. Nouvel essai avec la liste à jour.", exc)
                self._restart_sound()
                sd.play(audio, SAMPLE_RATE, device=self._output(audio_cfg.get("output_device")))
            stream = sd.get_stream()
            deadline = time.monotonic() + len(audio) / SAMPLE_RATE + STUCK_SECONDS
            while stream.active:
                if job.skipped.wait(0.05):
                    sd.stop()
                    break
                if time.monotonic() > deadline:  # casque débranché : certains pilotes ne finissent jamais
                    self._restart_sound()
                    raise RuntimeError(tr("la sortie audio ne répond pas : vérifie qu'elle est branchée, ou "
                                          "choisis-en une autre dans les Paramètres"))
