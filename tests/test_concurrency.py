"""Accès concurrents : interface, chats et synthèse travaillent dans des fils différents.

Ces tests n'attendent jamais « un peu » : ils provoquent les croisements eux-mêmes (verrous,
événements) ou, quand le croisement dépend de l'ordonnanceur de Python, le rendent très
probable en le forçant à changer de fil le plus souvent possible.
"""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def busy_switching():
    """Python change de fil toutes les microsecondes : une fenêtre de course devient visible."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(old)


def test_forget_voice_while_synthesis_fills_caches(engine, busy_switching):
    """La suppression d'une voix (fil de l'interface) oublie ses analyses pendant qu'une synthèse
    (autre fil) en range d'autres. Avant la correction : « dictionary changed size during
    iteration », et la voix n'était pas supprimée."""
    voice = SimpleNamespace(folder=Path("voix") / "saumon")
    stop = threading.Event()

    def synthesis():
        i = 0
        while not stop.is_set():
            engine.backends["expressif"].guides.put(f"voix/autre#{i}", None, ())
            i += 1
            if i % 50 == 0:
                engine.backends["expressif"].guides.clear()

    worker = threading.Thread(target=synthesis)
    worker.start()
    errors = []
    try:
        for _ in range(20000):
            try:
                engine.forget_voice(voice)
            except RuntimeError as exc:
                errors.append(exc)
                break
    finally:
        stop.set()
        worker.join()
    assert errors == []
