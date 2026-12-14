"""Cycle de vie des voix, sans interface graphique.

VoiceService garde cohérents ce qui concerne une voix à plusieurs endroits :
  * ses fichiers (extraits, fiche meta.json, extraits d'émotion, originaux) : VoiceLibrary ;
  * ses analyses sur disque (voix.pt, latents.pt) et en mémoire : TTSEngine ;
  * le nettoyage des extraits (séparateur Demucs) : cleanup.Cleaner.

L'interface (gui.py) n'appelle que ces méthodes, depuis ses fils de travail pour celles qui
sont longues, et se charge des questions, des messages et de l'affichage. Elle ne prend aucun
verrou et n'a pas à savoir quel cache effacer.

Verrous (dans cet ordre, jamais l'inverse) : _clean_lock (un nettoyage à la fois), puis
TTSEngine.lock (le temps de remplacer des fichiers, jamais pendant la séparation), puis le
verrou des fiches de voices.py.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from dataclasses import dataclass
from typing import Callable

from .voices import Voice, VoiceLibrary

log = logging.getLogger(__name__)


@dataclass
class Outcome:
    """Résultat d'une opération sur une voix qui peut réussir à moitié.

    voice : la voix enregistrée (None si l'opération a échoué) ; not_ready : l'erreur de son
    moteur, quand la voix est bien là mais n'a pas pu être préparée (elle le sera à sa première
    phrase)."""

    voice: Voice | None
    not_ready: Exception | None = None


class VoiceService:
    def __init__(self, library: VoiceLibrary, engine, cleaner=None):
        self.library = library
        self.engine = engine
        self.cleaner = cleaner
        self._clean_lock = threading.Lock()  # un seul nettoyage à la fois
        self._loading_lock = threading.Lock()
        self._loading = False

    # ------------------------------------------------------------------ moteurs
    def engines_in_use(self) -> list[str]:
        """Moteurs à charger : ceux des voix (le léger s'il n'y en a aucune)."""
        return self.engine.engines_for(self.library.list())

    def engines_to_load(self) -> list[str]:
        return [e for e in self.engines_in_use() if not self.engine.is_loaded(e)]

    @property
    def loading(self) -> bool:
        """Un chargement des moteurs au lancement est en cours."""
        return self._loading

    def begin_loading(self) -> bool:
        """Réserve le chargement des moteurs. Faux s'il est déjà en cours."""
        with self._loading_lock:
            if self._loading:
                return False
            self._loading = True
            return True

    def load_engines(self, engines) -> str:
        """Charge les moteurs (après begin_loading()). Retourne le périphérique."""
        try:
            return self.engine.load(engines)
        finally:
            with self._loading_lock:
                self._loading = False

    def needs_loading(self, engine_code: str) -> str | None:
        """Moteur qui fera parler une voix réglée sur engine_code, s'il n'est pas encore chargé."""
        engine = self.engine_for_code(engine_code)
        return None if self.engine.is_loaded(engine) else engine

    def engine_for_code(self, engine_code: str) -> str:
        from .engine import resolve_engine

        return resolve_engine(engine_code, self.engine.classic_allowed)

    def prepare(self, voice: Voice, on_loading: Callable[[str], None] | None = None,
                on_loaded: Callable[[str], None] | None = None) -> None:
        """Charge le moteur de la voix s'il le faut, puis l'analyse. Long : hors de l'interface."""
        engine = self.needs_loading(voice.engine)
        if engine:
            if on_loading:
                on_loading(engine)
            self.engine.load([engine])
            if on_loaded:
                on_loaded(engine)
        self.engine.prepare_voice(voice)

    def _try_prepare(self, voice: Voice, **callbacks) -> Exception | None:
        try:
            self.prepare(voice, **callbacks)
            return None
        except Exception as exc:
            log.exception("Préparation de la voix « %s » impossible", voice.name)
            return exc

    # ------------------------------------------------------------------ création, suppression
    @contextlib.contextmanager
    def _cleaning(self, cleaner):
        """Un seul nettoyage à la fois ; la mémoire du séparateur est rendue à la fin."""
        if cleaner is None:
            yield
            return
        with self._clean_lock:
            try:
                yield
            finally:
                cleaner.release()

    def create(self, name: str, files: list[str], language: str, engine: str, clean: bool,
               **callbacks) -> Outcome:
        """Crée la voix, puis la prépare. Lève une erreur si la voix n'a pas pu être enregistrée ;
        une voix enregistrée reste disponible même si sa préparation échoue (Outcome.not_ready)."""
        cleaner = self.cleaner if clean else None
        with self._cleaning(cleaner):  # séparateur rendu avant la préparation
            voice = self.library.create(name, files, language, consent=True, engine=engine, cleaner=cleaner)
        self.engine.forget_voice(voice)  # rend la mémoire d'une ancienne voix du même nom
        log.info("Voix « %s » créée (%.0f s d'audio, moteur %s)", voice.name, voice.duration, voice.engine)
        return Outcome(voice, self._try_prepare(voice, **callbacks))

    def delete(self, name: str) -> Voice | None:
        """Supprime la voix et tout ce qui la concerne. Lève OSError si un fichier résiste.

        Sans attendre le moteur : une phrase en cours peut finir ; la suivante ne trouvera plus la
        voix (voir SpeechQueue._prepare) et ses analyses ne correspondent plus à rien."""
        voice = self.library.get(name)
        if voice:
            self.engine.forget_voice(voice)
        self.library.delete(name)
        if voice:
            self.engine.forget_voice(voice)  # au cas où une phrase l'aurait analysée entre-temps
        return voice

    def set_engine(self, name: str, engine: str) -> Voice:
        """Change le moteur d'une voix (sans la préparer : voir prepare())."""
        voice = self.library.set_engine(name, engine)
        self.engine.forget_voice(voice)
        return voice

    # ------------------------------------------------------------------ extraits d'émotion
    def set_emotion_samples(self, name: str, style: str, files: list[str], clean: bool = False) -> float:
        """Remplace les extraits d'une émotion. Retourne leur durée totale. Long : hors de l'interface."""
        cleaner = self.cleaner if clean else None
        with self._cleaning(cleaner):
            total = self.library.set_style_samples(name, style, files, cleaner=cleaner)
        self._forget(name)
        return total

    def remove_emotion_samples(self, name: str, style: str) -> None:
        self.library.remove_style_samples(name, style)
        self._forget(name)

    def _forget(self, name: str) -> None:
        voice = self.library.get(name)
        if voice:
            self.engine.forget_voice(voice)

    # ------------------------------------------------------------------ nettoyage des extraits
    def to_clean(self) -> list[str]:
        return self.library.to_clean()

    def clean(self, names: list[str], on_voice: Callable[[str, int, int], None] | None = None,
              on_result: Callable[[str, Voice | None, Exception | None], None] | None = None) -> list[Voice]:
        """Nettoie les extraits de plusieurs voix, l'une après l'autre, puis prépare celles qui ont
        changé, une fois la mémoire du séparateur rendue. Une voix en échec garde ses extraits
        d'origine et reste utilisable ; une voix supprimée pendant son nettoyage n'est pas recréée.

        on_voice(nom, rang, total) annonce chaque voix ; on_result(nom, voix, erreur) son résultat
        (voix None et erreur None : supprimée entre-temps)."""
        cleaned: list[Voice] = []
        with self._cleaning(self.cleaner):
            for index, name in enumerate(names, 1):
                if on_voice:
                    on_voice(name, index, len(names))
                try:
                    # Verrou du moteur pris seulement pour remplacer les fichiers.
                    voice = self.library.clean(name, self.cleaner, self.engine.lock)
                except Exception as exc:
                    log.exception("Nettoyage de « %s » impossible : extraits d'origine gardés", name)
                    if on_result:
                        on_result(name, None, exc)
                    continue
                if voice is not None:
                    self.engine.forget_voice(voice)
                    cleaned.append(voice)
                if on_result:
                    on_result(name, voice, None)
        return cleaned

    def restore(self, name: str) -> Voice:
        """Remet les extraits d'avant le nettoyage."""
        with self._clean_lock:
            voice = self.library.restore(name, self.engine.lock)
        self.engine.forget_voice(voice)
        return voice

    def prepare_if_engine_ready(self, voice: Voice, on_start: Callable[[], None] | None = None,
                                **callbacks) -> bool:
        """Réanalyse une voix dont les extraits ont changé, si un moteur est déjà chargé (sinon :
        à sa première phrase). Faux si la préparation a échoué : elle sera refaite plus tard."""
        if not (self.engine.loaded or self.loading):
            return True
        if on_start:
            on_start()
        try:
            self.prepare(voice, **callbacks)
            return True
        except Exception as exc:
            log.warning("Analyse de « %s » reportée à sa première phrase : %s", voice.name, exc)
            return False
