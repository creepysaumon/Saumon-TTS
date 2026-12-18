"""File d'attente : synthèse puis lecture sur la carte son (simulée)."""

import copy
import time

import numpy as np
import pytest

from saumon_tts.commands import TTSRequest
from saumon_tts.config import DEFAULT_CONFIG
from saumon_tts.engine import SAMPLE_RATE
from saumon_tts import player as player_mod
from saumon_tts.player import LEAD_SECONDS, TAIL_SECONDS, SpeechQueue, find_output, list_output_devices


@pytest.fixture
def cfg():
    return copy.deepcopy(DEFAULT_CONFIG)


@pytest.fixture
def events():
    return []


@pytest.fixture
def sq(engine, library, voice, cfg, events):
    return SpeechQueue(engine, library, lambda: cfg, lambda kind, text: events.append((kind, text)))


def req(text, voice="Saumon", user="viewer"):
    return TTSRequest(user, user.capitalize(), voice, text)


def wait_until(cond, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_plays_in_order(sq, fake_sd, fake_model):
    for i in range(3):
        assert sq.add(req(f"message numéro {i}"))
    assert fake_sd.wait_played(3)
    assert [c["text"] for c in fake_model.generate_calls] == [f"message numéro {i}" for i in range(3)]
    assert all(p["sr"] == SAMPLE_RATE for p in fake_sd.played)


def test_events(sq, fake_sd, events):
    sq.add(req("bonjour"))
    assert fake_sd.wait_played(1)
    assert wait_until(lambda: ("idle", "") in events)
    kinds = [k for k, _ in events]
    assert kinds.index("info") < kinds.index("speaking") < kinds.index("idle")
    assert any("Viewer (Saumon) : bonjour" in t for k, t in events if k == "speaking")


def test_volume_and_device(sq, fake_sd, cfg):
    cfg["audio"]["volume"] = 0.5
    cfg["audio"]["output_device"] = 2
    sq.add(req("salut"))
    assert fake_sd.wait_played(1)
    played = fake_sd.played[0]
    assert played["device"] == 2
    lead = int(SAMPLE_RATE * LEAD_SECONDS)
    assert not played["audio"][:lead].any()  # la carte son se réveille avant la voix
    assert np.allclose(played["audio"][lead: lead + 100], 0.25)  # 0,5 (modèle) x 0,5 (volume)
    assert not played["audio"][-int(SAMPLE_RATE * TAIL_SECONDS):].any()


def test_volume_is_clipped(sq, fake_sd, cfg):
    cfg["audio"]["volume"] = 5  # limité à 1,5
    sq.add(req("fort"))
    assert fake_sd.wait_played(1)
    assert np.abs(fake_sd.played[0]["audio"]).max() <= 1.0


def test_speed_and_temperature_passed(sq, fake_sd, fake_model, cfg):
    cfg["audio"]["speed"] = 1.3
    cfg["audio"]["temperature"] = 0.4
    seen = {}
    real = sq.engine.stream
    sq.engine.stream = lambda *a, **k: seen.update(k) or real(*a, **k)
    sq.add(req("vite"))
    assert fake_sd.wait_played(1)
    assert seen["speed"] == 1.3 and seen["temperature"] == 0.4


def test_max_queue(sq, cfg, events, fake_sd):
    cfg["tts"]["max_queue"] = 2
    sq.set_paused(True)
    results = [sq.add(req(f"m{i}")) for i in range(6)]
    assert results[:2] == [True, True]
    assert results[-1] is False
    assert any("File pleine" in t for _, t in events)
    sq.set_paused(False)


def test_unknown_voice_is_skipped(sq, fake_sd, events):
    sq.add(req("perdu", voice="Inconnue"))
    sq.add(req("trouvé"))
    assert fake_sd.wait_played(1)
    assert ("error", "Voix introuvable : Inconnue") in events
    assert len(fake_sd.played) == 1


def test_synthesis_error_does_not_block_queue(sq, fake_sd, fake_model, events):
    fake_model.fail_on = "plante"
    sq.add(req("ça plante"))
    sq.add(req("ça marche"))
    assert fake_sd.wait_played(1)
    assert any(k == "error" and "Synthèse impossible" in t for k, t in events)


def test_playback_error_reported(sq, fake_sd, events):
    def broken(*a, **k):
        raise OSError("carte son débranchée")
    fake_sd.play = broken
    sq.add(req("aïe"))
    assert wait_until(lambda: any(k == "error" and "débranchée" in t for k, t in events))


def test_skip(sq, fake_sd):
    fake_sd.play_seconds = 30
    sq.add(req("très long message"))
    assert fake_sd.wait_played(1)
    t0 = time.monotonic()
    sq.skip()
    assert wait_until(lambda: fake_sd.stops == 1, timeout=2)
    assert time.monotonic() - t0 < 1


def test_clear(sq, fake_sd, events):
    fake_sd.play_seconds = 30
    for i in range(4):
        sq.add(req(f"m{i}"))
    assert fake_sd.wait_played(1)
    sq.clear()
    assert ("info", "File vidée") in events
    time.sleep(0.5)
    assert len(fake_sd.played) == 1
    assert sq.pending() == 0


def test_pause_and_resume(sq, fake_sd):
    sq.set_paused(True)
    sq.add(req("en pause"))
    time.sleep(0.5)
    assert fake_sd.played == []
    sq.set_paused(False)
    assert fake_sd.wait_played(1)


CABLE = "Câble virtuel (FakeAPI)"


def test_output_followed_by_name_when_numbers_change(sq, fake_sd, cfg):
    """Un casque branché avant le câble décale tous les numéros."""
    cfg["audio"]["output_device"] = CABLE
    fake_sd.outputs = ["Casque", "Haut-parleurs", "Câble virtuel"]
    sq.add(req("salut"))
    assert fake_sd.wait_played(1) and fake_sd.played[0]["device"] == 3


def test_output_plugged_back_is_found(sq, fake_sd, cfg, events):
    cfg["audio"]["output_device"] = CABLE
    fake_sd.outputs, fake_sd.plugged = ["Haut-parleurs"], ["Haut-parleurs", "Câble virtuel"]
    sq.add(req("salut"))
    assert fake_sd.wait_played(1) and fake_sd.played[0]["device"] == 2
    assert not any(kind == "error" for kind, _ in events)


def test_unplugged_output_uses_the_system_one_and_says_it_once(sq, fake_sd, cfg, events):
    cfg["audio"]["output_device"] = CABLE
    fake_sd.outputs = ["Haut-parleurs"]
    sq.add(req("un"))
    sq.add(req("deux"))
    assert fake_sd.wait_played(2) and [p["device"] for p in fake_sd.played] == [None, None]
    assert len([t for kind, t in events if kind == "error" and "introuvable" in t]) == 1


def test_output_lost_at_the_last_moment_is_tried_again(sq, fake_sd, monkeypatch):
    real, calls = fake_sd.play, []

    def play(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("Invalid device")
        real(*a, **k)

    monkeypatch.setattr(fake_sd, "play", play)
    sq.add(req("salut"))
    assert fake_sd.wait_played(1) and fake_sd.restarts == 1


def test_output_that_never_ends_does_not_block_the_queue(sq, fake_sd, events, monkeypatch):
    monkeypatch.setattr(player_mod, "STUCK_SECONDS", 0.1)
    fake_sd.play_seconds = 60
    sq.add(req("un"))
    sq.add(req("deux"))
    assert fake_sd.wait_played(2)
    assert any(kind == "error" and "ne répond pas" in t for kind, t in events)


def test_list_is_not_refreshed_while_playing(sq, fake_sd):
    fake_sd.play_seconds = 30
    sq.add(req("un"))
    assert fake_sd.wait_played(1)
    assert not sq.refresh_outputs() and fake_sd.restarts == 0
    sq.skip()
    assert wait_until(sq.refresh_outputs) and fake_sd.restarts == 1


@pytest.mark.parametrize("saved, index", [
    (None, None), ("", None), (12, 12), (99, None),
    ("Casque (MME)", 12), ("Casque (Windows WASAPI)", 40), ("casque", 12), ("Voicemeeter", 13),
    ("Casque USB (MME)", None), ("rien", None),
])
def test_find_output(saved, index):
    devices = [(12, "Casque (MME)"), (13, "Voicemeeter In 3 (VB-Audio) (MME)"), (40, "Casque (Windows WASAPI)")]
    found = find_output(saved, devices)
    assert (found[0] if found else None) == index


def test_list_output_devices(fake_sd):
    assert list_output_devices() == [(1, "Haut-parleurs (FakeAPI)"), (2, "Câble virtuel (FakeAPI)")]


def test_concurrent_sources_never_overlap(sq, fake_sd, cfg):
    """Multi-live : plusieurs chats ajoutent en même temps, la lecture reste une par une."""
    import threading

    cfg["tts"]["max_queue"] = 0  # pas de limite pour ce test
    fake_sd.play_seconds = 0.02
    barrier = threading.Barrier(4)

    def chat(platform):
        barrier.wait()
        for i in range(5):
            sq.add(req(f"{platform} message {i}", user=platform))

    threads = [threading.Thread(target=chat, args=(p,)) for p in ("twitch", "kick", "youtube", "tiktok")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake_sd.wait_played(20)
    assert fake_sd.overlaps == 0


def test_queue_limit_holds_with_concurrent_adds(sq, cfg, fake_sd):
    import threading

    sq.set_paused(True)  # rien ne sort de la file pendant le test
    cfg["tts"]["max_queue"] = 5
    results = []
    lock = threading.Lock()

    def chat():
        for i in range(10):
            ok = sq.add(req(f"message {i}"))
            with lock:
                results.append(ok)

    threads = [threading.Thread(target=chat) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    accepted = sum(results)
    # la synthèse peut déjà avoir sorti quelques messages de la file d'attente
    assert 5 <= accepted <= 5 + 4
    sq.set_paused(False)


# --------------------------------------------------------------------------- fils qui ne meurent jamais
def _broken_once(real):
    """Échoue au premier appel seulement."""
    calls = []

    def fn(*a, **k):
        calls.append(a)
        if len(calls) == 1:
            raise OSError("dossier verrouillé")
        return real(*a, **k)
    return fn


def test_voice_folder_error_does_not_kill_synthesis(sq, fake_sd, events):
    sq.library.get = _broken_once(sq.library.get)
    sq.add(req("perdu"))
    sq.add(req("entendu"))
    assert fake_sd.wait_played(1)
    assert any(k == "error" and "dossier verrouillé" in t for k, t in events)


@pytest.mark.parametrize("volume", ["fort", None, [1]])
def test_bad_volume_does_not_kill_playback(sq, fake_sd, cfg, events, volume):
    cfg["audio"]["volume"] = volume
    sq.add(req("perdu"))
    assert wait_until(lambda: any(k == "error" and "Lecture" in t for k, t in events))
    cfg["audio"]["volume"] = 1.0
    sq.add(req("entendu"))
    assert fake_sd.wait_played(1)


def test_event_handler_error_does_not_kill_threads(sq, fake_sd):
    def broken(kind, text):
        if kind != "info":
            raise RuntimeError("fenêtre fermée")
    sq.on_event = broken
    for i in range(3):
        sq.add(req(f"m{i}"))
    assert fake_sd.wait_played(3)


# --------------------------------------------------------------------------- passer pendant la synthèse
@pytest.fixture
def slow_model(fake_model):
    """Le modèle attend `gate` avant de rendre chaque phrase."""
    import threading

    fake_model.gate, fake_model.started = threading.Event(), threading.Event()
    real = fake_model.generate

    def generate(*a, **k):
        fake_model.started.set()
        assert fake_model.gate.wait(10)
        return real(*a, **k)
    fake_model.generate = generate
    return fake_model


def test_skip_during_synthesis(sq, fake_sd, slow_model):
    sq.add(req("Une phrase de spam. " * 40))  # plusieurs morceaux
    assert slow_model.started.wait(5)
    sq.skip()
    sq.add(req("la suite"))
    slow_model.gate.set()
    assert fake_sd.wait_played(1)
    time.sleep(0.2)
    texts = [c["text"] for c in slow_model.generate_calls]
    assert len(texts) == 2 and texts[-1] == "la suite"  # abandonné après le morceau en cours
    assert len(fake_sd.played) == 1


def test_skip_while_playing_keeps_the_next_message(sq, fake_sd, slow_model):
    fake_sd.play_seconds = 30
    slow_model.gate.set()
    sq.add(req("premier"))
    assert fake_sd.wait_played(1)
    slow_model.gate.clear()
    slow_model.started.clear()
    sq.add(req("second"))
    assert slow_model.started.wait(5)
    sq.skip()  # « premier » joue, « second » se prépare : seul le premier est passé
    assert wait_until(lambda: fake_sd.stops == 1, timeout=2)
    slow_model.gate.set()
    assert fake_sd.wait_played(2)


def test_clear_during_synthesis(sq, fake_sd, slow_model):
    sq.add(req("a"))
    sq.add(req("b"))
    assert slow_model.started.wait(5)
    sq.clear()
    slow_model.gate.set()
    sq.add(req("c"))
    assert fake_sd.wait_played(1)
    time.sleep(0.2)
    assert len(fake_sd.played) == 1 and slow_model.generate_calls[-1]["text"] == "c"


def test_skip_with_nothing_running_spares_the_next_message(sq, fake_sd):
    sq.skip()
    sq.add(req("bonjour"))
    assert fake_sd.wait_played(1)


def test_skip_while_paused(sq, fake_sd, fake_model):
    sq.set_paused(True)
    sq.add(req("un"))
    sq.add(req("deux"))
    assert wait_until(lambda: len(fake_model.generate_calls) == 2)
    sq.skip()
    sq.set_paused(False)
    assert fake_sd.wait_played(1)
    time.sleep(0.3)
    assert len(fake_sd.played) == 1


# --------------------------------------------------------------------------- fermeture de l'appli
def test_shutdown_during_playback_and_synthesis(sq, fake_sd, slow_model, events):
    """Fermeture pendant une lecture et une synthèse : la lecture est coupée, la synthèse
    s'arrête au morceau suivant, rien n'est plus accepté ni annoncé."""
    fake_sd.play_seconds = 30
    slow_model.gate.set()
    sq.add(req("premier"))
    assert fake_sd.wait_played(1)
    slow_model.gate.clear()
    slow_model.started.clear()
    sq.add(req("Une phrase longue. " * 40))
    assert slow_model.started.wait(5)
    before = len(events)
    sq.shutdown()
    assert wait_until(lambda: fake_sd.stops >= 1, timeout=2)  # lecture coupée
    slow_model.gate.set()
    assert wait_until(lambda: sq._jobs == [], timeout=5)
    assert len(slow_model.generate_calls) == 2  # « premier », puis un seul morceau du second
    assert not sq.add(req("trop tard")) and len(fake_sd.played) == 1
    assert not any(kind == "info" for kind, _ in events[before:])


def test_queue_full_under_many_chats(sq, fake_sd, slow_model, cfg, events):
    """Plusieurs chats ajoutent en même temps sur une file pleine : jamais plus que max_queue."""
    import threading

    cfg["tts"]["max_queue"] = 3
    accepted = []
    barrier = threading.Barrier(8)

    def chat(i):
        barrier.wait()
        accepted.append(sq.add(req(f"message {i}")))

    threads = [threading.Thread(target=chat, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert slow_model.started.wait(5)
    assert sum(accepted) <= 4  # 3 en attente + celui que le fil de synthèse a déjà pris
    assert any("File pleine" in text for _, text in events)
    slow_model.gate.set()
    assert fake_sd.wait_played(sum(accepted))


# --------------------------------------------------------------------------- mémoire rendue
def _watch_audio(sq, monkeypatch):
    import weakref

    refs = []
    real = sq._play

    def play(job):
        refs.append(weakref.ref(job.audio))
        return real(job)

    monkeypatch.setattr(sq, "_play", play)
    return refs


@pytest.mark.parametrize("ending", ["fin", "skip", "erreur", "fermeture"])
def test_message_sound_is_freed_once_played(sq, fake_sd, events, monkeypatch, ending):
    """Le son d'un message est rendu dès la fin de sa lecture, sans attendre le message suivant."""
    refs = _watch_audio(sq, monkeypatch)
    if ending == "erreur":
        def broken(*a, **k):
            raise RuntimeError("sortie en panne")
        fake_sd.play = broken
    if ending in ("skip", "fermeture"):
        fake_sd.play_seconds = 30
    sq.add(req("bonjour"))
    assert wait_until(lambda: refs)
    if ending == "skip":
        sq.skip()
    if ending == "fermeture":
        sq.shutdown()
    assert wait_until(lambda: refs[0]() is None, timeout=5)


# --------------------------------------------------------------------------- sortie gardée ouverte
def test_keep_open_uses_one_stream_for_all_messages(sq, fake_sd, cfg):
    cfg["audio"]["keep_open"] = True
    sq.add(req("premier"))
    sq.add(req("deuxième"))
    assert wait_until(lambda: sq.pending() == 0 and not sq._jobs)
    assert len(fake_sd.streams) == 1 and fake_sd.streams[0].active
    heard = fake_sd.streams[0].entry["audio"]
    lead = int(SAMPLE_RATE * LEAD_SECONDS)
    assert not heard[:lead].any()  # silence de réveil, une seule fois, à l'ouverture
    voiced = np.flatnonzero(heard)
    assert voiced.size and np.allclose(heard[voiced], 0.5 * 0.9)
    assert fake_sd.played == [fake_sd.streams[0].entry]  # pas de sounddevice.play


def test_keep_open_skip_and_unchecked(sq, fake_sd, cfg):
    cfg["audio"]["keep_open"] = True
    fake_sd.speed = 1.0  # lecture en temps réel : le temps de passer le message
    sq.add(req("un message assez long pour être passé pendant sa lecture"))
    assert wait_until(lambda: any(np.asarray(s.entry["audio"]).any() for s in fake_sd.streams))
    sq.skip()
    assert wait_until(lambda: not sq._jobs)
    stream = fake_sd.streams[0]
    assert stream.active  # passer ne ferme pas la sortie
    fake_sd.speed = 50.0
    cfg["audio"]["keep_open"] = False
    sq.add(req("salut"))
    assert fake_sd.wait_played(2)
    assert wait_until(lambda: stream.closed)


def test_keep_open_closed_on_shutdown(sq, fake_sd, cfg):
    cfg["audio"]["keep_open"] = True
    sq.add(req("salut"))
    assert wait_until(lambda: not sq._jobs and fake_sd.streams)
    sq.shutdown()
    assert fake_sd.streams[0].closed


# --------------------------------------------------------------------------- réglages de sortie enregistrés
# Le lecteur est prévenu par apply_output_settings() après chaque enregistrement des Paramètres.
import threading  # noqa: E402

LONG = "Une phrase assez longue pour plusieurs morceaux. " * 6  # lecture progressive


def save(sq, cfg, **audio):
    """Comme le bouton Enregistrer : réglages écrits, puis le lecteur prévenu."""
    cfg["audio"].update(audio)
    sq.apply_output_settings()


def idle(sq):
    return wait_until(lambda: sq.pending() == 0 and not sq._jobs)


def kept_after_one_message(sq, fake_sd, cfg, text="bonjour"):
    save(sq, cfg, keep_open=True)
    sq.add(req(text))
    assert idle(sq) and len(fake_sd.opened) == 1
    return fake_sd.opened[0]


def voiced(stream):
    return np.flatnonzero(stream.entry["audio"])


def held_playing(sq, fake_sd, text):
    """Lance `text` sur la sortie gardée ouverte et la bloque en pleine voix (carte figée) :
    la lecture est en cours tant que fake_sd.frozen reste vrai."""
    sq.add(req(text))
    assert wait_until(lambda: fake_sd.opened and voiced(fake_sd.opened[-1]).size)
    fake_sd.frozen = True
    assert sq._sound_lock.locked() and sq._jobs
    return fake_sd.opened[-1]


def heard_whole(sq, stream, text):
    """Le message entier est passé par la sortie, suivi de la marge de fin de 0,25 s."""
    expected = np.count_nonzero(sq.render(req(text)))
    heard = stream.entry["audio"]
    last = voiced(stream)[-1]
    return voiced(stream).size == expected and heard[last + 1:].size >= int(SAMPLE_RATE * TAIL_SECONDS)


def test_unchecked_while_idle_releases_at_once(sq, fake_sd, cfg):
    """1. Décochée au repos : rendue tout de suite, sans attendre."""
    stream = kept_after_one_message(sq, fake_sd, cfg)
    save(sq, cfg, keep_open=False)
    assert stream.closed and fake_sd.still_open() == []


def test_unchecked_without_any_later_message(sq, fake_sd, cfg):
    """2. Aucun message ensuite : la sortie reste rendue, rien n'est rouvert."""
    stream = kept_after_one_message(sq, fake_sd, cfg)
    save(sq, cfg, keep_open=False)
    sq.apply_output_settings()  # enregistré une deuxième fois : sans effet
    assert stream.closed and len(fake_sd.opened) == 1 and fake_sd.still_open() == []


@pytest.mark.parametrize("text", ["bonjour tout le monde", LONG], ids=["un-seul-tenant", "progressive"])
def test_unchecked_while_playing_finishes_then_releases(sq, fake_sd, cfg, monkeypatch, text):
    """3 et 4. Décochée pendant une lecture classique ou progressive : le message finit
    normalement, avec sa marge de fin, puis la sortie est rendue."""
    modes = []
    real = sq._play
    monkeypatch.setattr(sq, "_play", lambda job: modes.append(job.parts is not None) or real(job))
    save(sq, cfg, keep_open=True)
    stream = held_playing(sq, fake_sd, text)
    save(sq, cfg, keep_open=False)
    assert not stream.closed and sq._jobs  # rien n'est coupé
    fake_sd.frozen = False
    assert idle(sq) and wait_until(lambda: stream.closed)
    assert heard_whole(sq, stream, text)
    assert modes == [text == LONG]
    assert fake_sd.still_open() == []


def test_unchecked_with_messages_waiting(sq, fake_sd, cfg):
    """5. Décochée avec des messages en attente : le premier finit sur la sortie gardée, les
    suivants passent par une lecture normale, un par un, sans perdre la file."""
    save(sq, cfg, keep_open=True)
    sq.set_paused(True)
    for i in range(3):
        sq.add(req(f"message numéro {i}"))
    sq.set_paused(False)
    assert wait_until(lambda: fake_sd.opened and voiced(fake_sd.opened[0]).size)
    fake_sd.frozen = True
    stream = fake_sd.opened[0]
    save(sq, cfg, keep_open=False)
    fake_sd.frozen = False
    assert idle(sq) and stream.closed
    assert len(fake_sd.played) == 3 and [("stream" in p) for p in fake_sd.played] == [True, False, False]
    assert fake_sd.overlaps == 0 and fake_sd.still_open() == []


def test_checked_before_the_first_message_opens_nothing(sq, fake_sd, cfg):
    """6. Cochée avant toute lecture : rien n'est ouvert avant le premier message."""
    save(sq, cfg, keep_open=True)
    assert fake_sd.opened == []
    sq.add(req("un"))
    sq.add(req("deux"))
    assert idle(sq) and len(fake_sd.opened) == 1 and fake_sd.opened[0].active


def test_checked_again_after_release(sq, fake_sd, cfg):
    """7. Recochée après fermeture : rouverte au message suivant, puis réutilisée."""
    first = kept_after_one_message(sq, fake_sd, cfg)
    save(sq, cfg, keep_open=False)
    save(sq, cfg, keep_open=True)
    assert first.closed and len(fake_sd.opened) == 1
    sq.add(req("un"))
    sq.add(req("deux"))
    assert idle(sq) and len(fake_sd.opened) == 2 and fake_sd.still_open() == [fake_sd.opened[1]]
    assert voiced(fake_sd.opened[1])[0] >= int(SAMPLE_RATE * LEAD_SECONDS)  # réveil de 0,15 s gardé


def test_output_changed_while_idle(sq, fake_sd, cfg):
    """8. Autre sortie au repos : l'ancienne est rendue tout de suite, la nouvelle ouverte au
    message suivant seulement."""
    stream = kept_after_one_message(sq, fake_sd, cfg)
    save(sq, cfg, output_device=CABLE)
    assert stream.closed and len(fake_sd.opened) == 1
    sq.add(req("salut"))
    assert idle(sq) and len(fake_sd.opened) == 2 and fake_sd.opened[1].entry["device"] == 2
    assert fake_sd.most_open == 1


def test_output_changed_while_playing(sq, fake_sd, cfg):
    """9. Autre sortie pendant une lecture : le message finit sur l'ancienne, puis elle est rendue ;
    jamais deux sorties ouvertes à la fois."""
    save(sq, cfg, keep_open=True)
    stream = held_playing(sq, fake_sd, "bonjour tout le monde")
    save(sq, cfg, output_device=CABLE)
    assert not stream.closed
    fake_sd.frozen = False
    assert idle(sq) and wait_until(lambda: stream.closed)
    assert heard_whole(sq, stream, "bonjour tout le monde")
    sq.add(req("salut"))
    assert idle(sq) and fake_sd.opened[-1].entry["device"] == 2
    assert fake_sd.most_open == 1 and fake_sd.still_open() == [fake_sd.opened[-1]]


def test_other_settings_keep_the_output(sq, fake_sd, cfg):
    """10. Volume, vitesse, température, langue... : la sortie n'est ni fermée ni rouverte."""
    stream = kept_after_one_message(sq, fake_sd, cfg)
    save(sq, cfg, volume=0.5, speed=1.2, temperature=0.4)
    cfg["ui"]["language"] = "en"
    sq.apply_output_settings()
    assert not stream.closed and stream.active
    before = voiced(stream).size
    sq.add(req("plus bas"))
    assert idle(sq) and len(fake_sd.opened) == 1
    assert np.isclose(np.abs(stream.entry["audio"][voiced(stream)[before:]]).max(), 0.25, atol=0.01)  # nouveau volume


def test_quick_toggles(sq, fake_sd, cfg):
    """11. Cochée et décochée vite, plusieurs fois : le dernier état enregistré l'emporte."""
    for _ in range(50):
        save(sq, cfg, keep_open=True)
        save(sq, cfg, keep_open=False)
    assert fake_sd.opened == []  # ouverture différée : rien sans message
    stream = kept_after_one_message(sq, fake_sd, cfg)
    for i in range(52):  # dernier : i = 51, cochée
        save(sq, cfg, keep_open=i % 2 == 1)
    assert stream.closed and fake_sd.still_open() == []  # rendue au premier décochage, pas rouverte
    sq.add(req("après"))  # dernier état : cochée, donc ouverte à ce message et gardée
    assert idle(sq) and len(fake_sd.opened) == 2 and fake_sd.still_open() == [fake_sd.opened[1]]
    save(sq, cfg, keep_open=False)
    assert fake_sd.still_open() == []


def test_unplugged_output_is_released(sq, fake_sd, cfg):
    """12. Carte USB débranchée : le flux mort est rendu à l'enregistrement, et un message
    suivant rouvre une sortie sans rester bloqué."""
    stream = kept_after_one_message(sq, fake_sd, cfg)
    stream.active = False  # PortAudio : flux arrêté par la disparition de l'appareil

    def gone():
        raise OSError("Unanticipated host error")
    stream.abort = gone
    sq.apply_output_settings()  # réglages enregistrés sans changement : flux mort quand même rendu
    assert stream.closed and sq._kept is None
    sq.add(req("rebranché"))
    assert idle(sq) and len(fake_sd.opened) == 2 and fake_sd.opened[1].active


def test_shutdown_during_reconfiguration(sq, fake_sd, cfg):
    """13. Fermeture de l'appli pendant des enregistrements et des lectures : rien ne reste
    ouvert, rien n'est rouvert ensuite, aucun blocage."""
    cfg["tts"]["max_queue"] = 0
    save(sq, cfg, keep_open=True)
    for i in range(5):
        sq.add(req(f"message {i}"))
    assert wait_until(lambda: fake_sd.opened)
    stop = threading.Event()

    def settings():
        i = 0
        while not stop.is_set():
            save(sq, cfg, keep_open=i % 2 == 0, output_device=(None, CABLE)[i % 3 == 0])
            i += 1

    t = threading.Thread(target=settings, daemon=True)
    t.start()
    closer = threading.Thread(target=sq.shutdown, daemon=True)
    closer.start()
    closer.join(5)
    stop.set()
    t.join(5)
    assert not closer.is_alive() and not t.is_alive()
    assert wait_until(lambda: not sq._jobs)
    sq.apply_output_settings()
    assert fake_sd.still_open() == []


def test_close_errors_do_not_leak(sq, fake_sd, cfg, caplog):
    """14. abort() et close() qui échouent : la sortie est oubliée quand même, sans exception,
    close() est tenté même si abort() échoue, et la file continue."""
    stream = kept_after_one_message(sq, fake_sd, cfg)
    calls = []

    def broken(name):
        def f():
            calls.append(name)
            raise OSError(f"{name} impossible")
        return f
    stream.abort, stream.close = broken("abort"), broken("close")
    save(sq, cfg, keep_open=False)
    assert calls == ["abort", "close"] and sq._kept is None
    assert "Fermeture de la sortie audio gardée ouverte impossible" in caplog.text
    save(sq, cfg, keep_open=False)  # deuxième fermeture : sans effet
    assert calls == ["abort", "close"]
    stream.active = False
    sq.add(req("ça continue"))
    assert idle(sq) and len(fake_sd.played) == 2


def test_saving_never_waits_for_the_playback(sq, fake_sd, cfg):
    """15. Enregistrer pendant une lecture (sortie tenue) rend la main tout de suite au fil de
    l'interface : la sortie est rendue plus tard, par la lecture elle-même."""
    save(sq, cfg, keep_open=True)
    stream = held_playing(sq, fake_sd, "bonjour tout le monde")
    t0 = time.monotonic()
    for _ in range(100):
        save(sq, cfg, keep_open=False)
    assert time.monotonic() - t0 < 0.5  # 100 enregistrements, aucun n'attend la lecture
    assert sq._sound_lock.locked() and not stream.closed
    fake_sd.frozen = False
    assert wait_until(lambda: stream.closed)


def test_saving_during_synthesis(sq, fake_sd, cfg, slow_model):
    """Enregistrer pendant une synthèse : la synthèse n'est pas touchée, la sortie est rendue."""
    slow_model.gate.set()
    stream = kept_after_one_message(sq, fake_sd, cfg)
    slow_model.gate.clear()
    slow_model.started.clear()
    sq.add(req("pendant la synthèse"))
    assert slow_model.started.wait(5)
    save(sq, cfg, keep_open=False)
    assert stream.closed
    slow_model.gate.set()
    assert idle(sq) and len(fake_sd.played) == 2 and "stream" not in fake_sd.played[1]
    assert [c["text"] for c in slow_model.generate_calls][-1] == "pendant la synthèse"


def test_skip_clear_shutdown_and_saving_together(sq, fake_sd, cfg):
    """skip(), clear(), enregistrements et nouveaux messages en même temps : jamais deux
    lectures à la fois, la file continue, puis tout est rendu à la fermeture."""
    cfg["tts"]["max_queue"] = 0
    save(sq, cfg, keep_open=True)
    barrier = threading.Barrier(4)
    errors = []

    def run(fn):
        try:
            barrier.wait()
            for i in range(40):
                fn(i)
        except Exception as exc:  # pragma: no cover - signalé par l'assertion
            errors.append(exc)

    jobs = [lambda i: sq.add(req(f"m{i}")), lambda i: sq.skip(), lambda i: i % 10 or sq.clear(),
            lambda i: save(sq, cfg, keep_open=i % 3 != 0)]
    threads = [threading.Thread(target=run, args=(fn,)) for fn in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors and idle(sq)
    assert fake_sd.overlaps == 0 and fake_sd.most_open <= 1
    save(sq, cfg, keep_open=False)
    played = len(fake_sd.played)
    sq.add(req("encore là"))  # la file n'est pas bloquée
    assert fake_sd.wait_played(played + 1) and idle(sq)
    sq.shutdown()
    assert fake_sd.still_open() == []


def test_stress_hundred_cycles(sq, fake_sd, cfg):
    """100 cycles : cochée, un message, décochée. Autant de fermetures que d'ouvertures,
    jamais deux sorties ouvertes, rien après l'arrêt."""
    fake_sd.speed = 400.0
    for i in range(100):
        save(sq, cfg, keep_open=True, output_device=(None, CABLE)[i % 2])
        sq.add(req(f"cycle {i}"))
        assert idle(sq), i
        assert len(fake_sd.still_open()) == 1, i
        save(sq, cfg, keep_open=False)
        assert fake_sd.still_open() == [], i
    assert len(fake_sd.opened) == 100 and all(s.closed for s in fake_sd.opened)
    assert fake_sd.most_open == 1 and fake_sd.overlaps == 0
    assert [s.entry["device"] for s in fake_sd.opened[:2]] == [None, 2]
    sq.shutdown()
    assert fake_sd.still_open() == []


def test_stress_saving_while_messages_play(sq, fake_sd, cfg, events):
    """Stress : un autre fil enregistre sans arrêt pendant 100 messages ; à la fin le dernier
    état enregistré est appliqué et rien ne fuit."""
    cfg["tts"]["max_queue"] = 0
    fake_sd.speed = 400.0
    stop = threading.Event()

    def settings():
        i = 0
        while not stop.is_set():
            save(sq, cfg, keep_open=i % 2 == 0, output_device=(None, CABLE)[i % 5 == 0])
            i += 1
            time.sleep(0.001)  # laisse respirer le fil de lecture (pas une synchronisation)

    t = threading.Thread(target=settings, daemon=True)
    t.start()
    try:
        for i in range(100):
            sq.add(req(f"m{i}"))
        assert wait_until(lambda: events.count(("idle", "")) == 100, timeout=60) and idle(sq)
    finally:
        stop.set()
        t.join(5)
    save(sq, cfg, keep_open=False)
    assert fake_sd.still_open() == [] and fake_sd.most_open == 1 and fake_sd.overlaps == 0
    sq.shutdown()
    assert fake_sd.still_open() == []
