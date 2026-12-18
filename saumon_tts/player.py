"""File d'attente : synthèse dans un thread, lecture audio dans un autre."""

from __future__ import annotations

import collections
import contextlib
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
# Silences ajoutés à la lecture seulement (pas à l'export) : une carte son USB avale souvent le
# début d'un flux qui vient de s'ouvrir, et parfois la fin juste avant sa fermeture.
LEAD_SECONDS = 0.15
TAIL_SECONDS = 0.25  # en plus du silence de fin du moteur
AHEAD = 3            # messages fabriqués d'avance au plus (en plus de celui qu'on entend)
MARGIN = 1.3         # la suite du message est supposée 30 % plus lente à fabriquer que le début


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * seconds), dtype=np.float32)


def _ending() -> queue.Queue:
    """Morceaux d'une fin de lecture : la marge de silence, puis la fin."""
    parts = queue.Queue()
    parts.put(_silence(TAIL_SECONDS))
    parts.put(None)
    return parts


def _alive(stream) -> bool:
    """Le flux joue-t-il encore ? Faux aussi s'il ne répond plus (appareil débranché)."""
    try:
        return bool(stream.active)
    except Exception:
        return False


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
        self.audio: np.ndarray | None = None  # tout le message, quand il est prêt d'un seul tenant
        self.parts: queue.Queue | None = None  # lecture progressive : morceaux, puis None à la fin
        self.skipped = threading.Event()


def can_start(spent: float, ready: float, chars: int, left, margin: float = MARGIN) -> bool:
    """La lecture peut-elle commencer sans trou, alors que la suite du message se fabrique encore ?

    spent : secondes de calcul depuis le début du message ; ready : secondes de son déjà prêtes,
    pour `chars` caractères ; left : longueur (caractères) de chaque morceau restant. La suite est
    estimée au même débit (son par caractère) et à la même vitesse de calcul, `margin` fois plus
    lente. Chaque morceau doit être prêt avant que la lecture l'atteigne."""
    if not left:
        return True
    if ready <= 0 or chars <= 0:
        return False
    per_char, cost = ready / chars, spent / ready
    done, heard = 0.0, ready
    for size in left:
        seconds = size * per_char
        done += seconds * cost * margin
        if done > heard:
            return False
        heard += seconds
    return True


class _Feed:
    """Son à jouer, rempli au fur et à mesure, lu par la sortie audio (fonction de rappel)."""

    def __init__(self):
        self._blocks: collections.deque[np.ndarray] = collections.deque()
        self._lock = threading.Lock()
        self.closed = False  # plus rien ne viendra
        self.played = 0      # échantillons remis à la sortie
        self.missed = 0      # appels sans rien à jouer alors que la suite était attendue

    def push(self, audio: np.ndarray) -> None:
        if audio.size:
            with self._lock:
                self._blocks.append(audio.astype(np.float32, copy=False))

    def empty(self) -> bool:
        with self._lock:
            return not self._blocks

    def clear(self) -> None:
        """Oublie ce qui n'a pas encore été remis à la sortie (message passé)."""
        with self._lock:
            self._blocks.clear()

    def callback(self, outdata, frames, _time, _status) -> None:
        out = outdata[:, 0] if outdata.ndim == 2 else outdata
        filled = 0
        with self._lock:
            while filled < frames and self._blocks:
                block = self._blocks[0]
                n = min(frames - filled, block.size)
                out[filled: filled + n] = block[:n]
                filled += n
                if n == block.size:
                    self._blocks.popleft()
                else:
                    self._blocks[0] = block[n:]
            if filled < frames and not self.closed:
                self.missed += 1
        out[filled:] = 0
        self.played += filled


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
        self._audio: queue.Queue[_Job] = queue.Queue()
        # Place pour un message fabriqué d'avance : prise avant sa synthèse, rendue quand sa lecture
        # commence. Le fil de synthèse n'attend donc jamais en tenant le verrou du moteur.
        self._ahead = threading.Semaphore(AHEAD)
        self._jobs: list[_Job] = []  # tous les messages pas encore finis, dans l'ordre
        self._sd = None  # module sounddevice
        self._sound_lock = threading.Lock()  # tenu pendant une lecture
        self._missing: str | int | None = None  # sortie introuvable déjà signalée
        # Sortie gardée ouverte entre les messages (réglage audio « keep_open ») :
        # (flux, _Feed, sortie demandée). Elle joue du silence quand il n'y a rien à dire.
        self._kept: tuple | None = None
        # Réglages de sortie enregistrés depuis la dernière vérification de la sortie gardée ouverte.
        self._output_changed = threading.Event()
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

    def render(self, req: TTSRequest) -> np.ndarray:
        """Fabrique le son d'un message sans le jouer ni passer par la file (export). Bloquant, à
        appeler dans un fil de travail ; Cancelled si l'appli se ferme."""
        voice = self.library.get(req.voice)
        if voice is None:
            raise ValueError(tr("Voix introuvable : {name}", name=req.voice))
        return self.engine.synthesize(req.text, voice, cancelled=lambda: self._closed, **self._voice_settings())

    def _voice_settings(self) -> dict:
        audio_cfg = self.get_config()["audio"]
        return {"speed": float(audio_cfg.get("speed", 1.0)),
                "temperature": float(audio_cfg.get("temperature", 0.8)),
                "get_voice": self.library.get}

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
        with self._sound_lock:  # attend la fin de la lecture en cours, coupée dans les 50 ms
            self._close_kept()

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
                    if q is self._audio:
                        self._ahead.release()

    def apply_output_settings(self) -> None:
        """À appeler après l'enregistrement des réglages audio. La sortie gardée ouverte est rendue
        si l'option est décochée ou si une autre sortie est choisie : tout de suite au repos, à la
        fin du message en cours sinon. N'attend jamais : sans risque depuis le fil de l'interface.
        La nouvelle sortie n'est ouverte qu'au prochain message."""
        self._output_changed.set()
        self._settle_output()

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
        job.audio = None  # le son est rendu dès la fin du message

    def _tell(self, kind: str, text: str) -> None:
        try:
            self.on_event(kind, text)
        except Exception:  # fenêtre en cours de fermeture, par exemple
            log.exception("Événement perdu")

    def _synth_loop(self) -> None:
        while True:
            self._synthesize(self._requests.get())  # dans une méthode : rien ne reste en mémoire entre deux messages

    def _synthesize(self, job: _Job) -> None:
        self._ahead.acquire()
        queued = False
        try:
            queued = not job.skipped.is_set() and self._prepare(job)
        except Cancelled:
            pass
        except Exception as exc:
            log.exception("Synthèse impossible")
            self._tell("error", tr("Synthèse impossible : {error}", error=explain(exc)))
        finally:
            parts = job.parts
            if parts is not None:
                parts.put(None)  # fin du message, même coupé par une erreur
        if parts is None and queued and not job.skipped.is_set():
            self._audio.put(job)
        elif parts is None:
            self._ahead.release()
            self._finish(job)

    def _prepare(self, job: _Job) -> bool:
        """Fabrique le message. Un message de plusieurs morceaux passe en lecture progressive
        (job.parts, mis dans la file de lecture) dès que la suite peut arriver à temps ; sinon
        il sort d'un seul tenant (job.audio)."""
        req = job.req
        voice = self.library.get(req.voice)
        if voice is None:
            self._tell("error", tr("Voix introuvable : {name}", name=req.voice))
            return False
        start = time.monotonic()
        pieces = self.engine.stream(req.text, voice, cancelled=job.skipped.is_set, **self._voice_settings())
        held: list[np.ndarray] = []
        chars = 0
        with contextlib.closing(pieces):
            for piece in pieces:
                if job.parts is not None:
                    job.parts.put(piece.audio)
                    continue
                held.append(piece.audio)
                chars += piece.chars
                ready = sum(a.size for a in held) / SAMPLE_RATE
                if piece.left and not job.skipped.is_set() and can_start(time.monotonic() - start, ready, chars, piece.left):
                    job.parts = queue.Queue()
                    for audio in held:
                        job.parts.put(audio)
                    held = []
                    self._audio.put(job)
        if job.parts is None:
            job.audio = held[0] if len(held) == 1 else np.concatenate(held).astype(np.float32)
        return True

    def _play_loop(self) -> None:
        try:
            self._sound()
        except Exception:  # nouvel essai, avec un message d'erreur, à la première lecture
            log.exception("Système audio indisponible")
        while True:
            self._play_one(self._audio.get())  # dans une méthode : rien ne reste en mémoire entre deux messages

    def _play_one(self, job: _Job) -> None:
        self._ahead.release()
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
        self._settle_output()  # réglages enregistrés pendant la lecture, même passée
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
        self._close_kept()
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
        if self.get_config()["audio"].get("keep_open", False):
            self._play_kept(job)
            return
        with self._sound_lock:
            self._close_kept()  # option décochée depuis le dernier message
        if job.parts is not None:
            self._play_parts(job)
            return
        with self._sound_lock:
            sd = self._sound()
            audio_cfg = self.get_config()["audio"]
            volume = max(0.0, min(1.5, float(audio_cfg.get("volume", 0.9))))
            audio = np.concatenate([_silence(LEAD_SECONDS), np.clip(job.audio * volume, -1, 1),
                                    _silence(TAIL_SECONDS)]).astype(np.float32)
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

    def _play_parts(self, job: _Job) -> None:
        """Lecture progressive : un seul flux audio pour tout le message, rempli au fur et à mesure.
        Les morceaux se suivent sans trou ; !ttsskip coupe dans les 50 ms."""
        with self._sound_lock:
            sd = self._sound()
            audio_cfg = self.get_config()["audio"]
            volume = max(0.0, min(1.5, float(audio_cfg.get("volume", 0.9))))
            feed = _Feed()

            def open_stream():
                return sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                       device=self._output(audio_cfg.get("output_device")), callback=feed.callback)

            try:
                stream = open_stream()
            except Exception as exc:  # appareil débranché depuis la dernière lecture
                log.warning("Sortie audio : %s. Nouvel essai avec la liste à jour.", exc)
                self._restart_sound()
                stream = open_stream()
            try:
                self._feed(job, feed, stream, volume)
            finally:
                stream.close()
            if feed.missed:
                log.info("Lecture progressive : %d attentes de la suite du message.", feed.missed)

    def _settle_output(self) -> None:
        """Rend la sortie gardée ouverte si elle ne convient plus aux réglages enregistrés.
        N'attend pas _sound_lock : celui qui le tient (une lecture) repasse ici en le lâchant,
        et voit alors les derniers réglages."""
        while self._output_changed.is_set() and self._sound_lock.acquire(blocking=False):
            try:
                self._output_changed.clear()  # avant de lire les réglages : rien n'est manqué
                if self._kept is not None and not self._kept_suits(self.get_config()["audio"]):
                    self._close_kept()
            finally:
                self._sound_lock.release()

    def _kept_suits(self, audio_cfg: dict) -> bool:
        """La sortie gardée ouverte convient-elle encore à ces réglages audio ? Avec _sound_lock."""
        kept = self._kept
        if kept is None or self._closed or not audio_cfg.get("keep_open", False):
            return False
        return kept[2] == audio_cfg.get("output_device") and _alive(kept[0])

    def _close_kept(self) -> None:
        """Ferme la sortie gardée ouverte, s'il y en a une ; sans effet la deuxième fois.
        Avec _sound_lock (ou à sa place)."""
        kept, self._kept = self._kept, None
        if kept is None:
            return
        log.info("Sortie audio gardée ouverte refermée.")
        for step in (kept[0].abort, kept[0].close):  # close même si abort échoue
            try:
                step()
            except Exception:  # appareil déjà débranché
                log.warning("Fermeture de la sortie audio gardée ouverte impossible", exc_info=True)

    def _kept_stream(self, audio_cfg: dict) -> tuple:
        """Sortie gardée ouverte pour ces réglages, ouverte (ou rouverte sur une autre sortie) au
        besoin. Rend (flux, _Feed, vient d'être ouverte)."""
        if self._kept_suits(audio_cfg):
            return self._kept[0], self._kept[1], False
        self._close_kept()
        saved = audio_cfg.get("output_device")
        sd = self._sound()
        feed = _Feed()
        feed.closed = True  # rien n'est attendu : du silence, sans compter d'attente

        def open_stream():
            return sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                   device=self._output(saved), callback=feed.callback)

        try:
            stream = open_stream()
        except Exception as exc:  # appareil débranché depuis la dernière lecture
            log.warning("Sortie audio : %s. Nouvel essai avec la liste à jour.", exc)
            self._restart_sound()
            stream = open_stream()
        stream.start()
        self._kept = (stream, feed, saved)
        log.info("Sortie audio gardée ouverte.")
        return stream, feed, True

    def _play_kept(self, job: _Job) -> None:
        """Lecture sur la sortie gardée ouverte : la carte son ne se rendort pas entre deux messages,
        le début de la voix n'est donc plus avalé."""
        with self._sound_lock:
            if job.skipped.is_set():  # fermeture de l'appli pendant l'attente : rien à rouvrir
                return
            audio_cfg = self.get_config()["audio"]
            volume = max(0.0, min(1.5, float(audio_cfg.get("volume", 0.9))))
            stream, feed, fresh = self._kept_stream(audio_cfg)
            parts = job.parts
            if parts is None:  # message d'un seul tenant : un seul morceau
                parts = queue.Queue()
                parts.put(job.audio)
                parts.put(None)
            if fresh:
                feed.push(_silence(LEAD_SECONDS))  # la carte vient de s'ouvrir
            feed.closed = False
            try:
                self._pour_kept(job, parts, feed, volume)
                if (not job.skipped.is_set() and _alive(stream)
                        and not self._kept_suits(self.get_config()["audio"])):
                    # réglages changés pendant le message : la sortie va être refermée, la fin du
                    # son a droit à la même marge qu'une lecture sans sortie gardée ouverte
                    self._pour_kept(job, _ending(), feed, volume)
            except Exception:
                self._close_kept()
                raise
            finally:
                feed.closed = True
            # Ce que la sortie a reçu doit encore passer dans ses tampons avant le message suivant.
            if not job.skipped.is_set():
                job.skipped.wait(float(getattr(stream, "latency", 0) or 0) + 0.05)

    def _pour_kept(self, job: _Job, parts: queue.Queue, feed: _Feed, volume: float) -> None:
        done = False
        played, since = feed.played, time.monotonic()
        while True:
            while not done:
                try:
                    part = parts.get_nowait()
                except queue.Empty:
                    break
                if part is None:
                    done = True
                else:
                    feed.push(np.clip(part * volume, -1, 1))
            if job.skipped.wait(0.05):
                feed.clear()
                return
            if feed.played != played or (feed.empty() and not done):  # la sortie avance, ou attend la suite
                played, since = feed.played, time.monotonic()
            elif time.monotonic() - since > STUCK_SECONDS:  # casque débranché : la sortie ne lit plus rien
                self._restart_sound()
                raise RuntimeError(tr("la sortie audio ne répond pas : vérifie qu'elle est branchée, ou "
                                      "choisis-en une autre dans les Paramètres"))
            if done and feed.empty():
                return

    def _feed(self, job: _Job, feed: _Feed, stream, volume: float) -> None:
        def pour() -> bool:
            """Verse les morceaux arrivés ; faux une fois le dernier versé."""
            while True:
                try:
                    part = job.parts.get_nowait()
                except queue.Empty:
                    return True
                if part is None:
                    feed.push(_silence(TAIL_SECONDS))
                    feed.closed = True
                    return False
                feed.push(np.clip(part * volume, -1, 1))

        feed.push(_silence(LEAD_SECONDS))
        pour()
        stream.start()
        played, since = feed.played, time.monotonic()
        while True:
            if job.skipped.wait(0.05):
                stream.abort()
                return
            more = pour() if not feed.closed else False
            if feed.played != played or (feed.empty() and more):  # la sortie avance, ou attend la suite
                played, since = feed.played, time.monotonic()
            elif time.monotonic() - since > STUCK_SECONDS:  # casque débranché : la sortie ne lit plus rien
                stream.abort()
                self._restart_sound()
                raise RuntimeError(tr("la sortie audio ne répond pas : vérifie qu'elle est branchée, ou "
                                      "choisis-en une autre dans les Paramètres"))
            if feed.closed and feed.empty():
                stream.stop()  # attend la fin de ce que la sortie a déjà reçu
                return
