"""Moteur léger : choix de l'extrait imité, programme à part, téléchargements vérifiés."""

import hashlib
import io
import sys
import zipfile

import numpy as np
import pytest
import soundfile as sf

from saumon_tts import light
from saumon_tts.engine import SAMPLE_RATE

# Faux llama-server : répond comme le vrai, refuse sans la clé, meurt sur la carte si on le demande.
SERVER = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
import struct
mode, port = sys.argv[1], int(sys.argv[2])
if mode == "crash": sys.exit(3)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ok = self.headers["Authorization"] == "Bearer " + os.environ["LLAMA_API_KEY"]
        if mode == "die": os._exit(5)
        self.send_response(200 if ok and mode != "error" else 500); self.end_headers()
        self.wfile.write(struct.pack("<f", 0.25) * (100 * len(body["input"])))
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


@pytest.fixture
def server(tmp_path, fake_light):
    """Fabrique de moteurs branchés sur le faux serveur : (sur la carte, sur le processeur)."""
    script = tmp_path / "serveur.py"
    script.write_text(SERVER, encoding="utf-8")
    made = []

    def factory(gpu="ok", cpu="ok"):
        class Model(fake_light.real):
            def command(self, port):
                return [sys.executable, str(script), cpu if self.cpu else gpu, str(port)]

        model = Model(tmp_path / "llama-server", tmp_path)
        made.append(model)
        return model

    yield factory
    for m in made:
        m.close()


def test_speaks_through_the_server(server):
    model = server()
    wav = model.speak("Bonjour", "fr", b"RIFF")
    assert wav.dtype == np.float32 and wav.size == 700 and wav[0] == 0.25 and not model.cpu
    process = model._process
    model.close()
    assert process.poll() is not None


@pytest.mark.parametrize("broken", ["crash", "die", "error"])
def test_falls_back_to_cpu(server, broken):
    """Échec au démarrage, plantage ou erreur pendant une phrase : elle est lue quand même."""
    model = server(gpu=broken)
    assert model.speak("Bonjour", "fr", b"RIFF").size == 700
    assert model.cpu


def test_card_is_tried_again_after_a_failure(server, monkeypatch):
    model = server(gpu="die")
    model.speak("Bonjour", "fr", b"RIFF")
    assert model.cpu and not model.retry.ready() and model.retry.delay == 240
    monkeypatch.setattr(model, "command", lambda port, real=model.command: [
        "ok" if a == "die" else a for a in real(port)])
    model.try_card()  # appelé par le moteur quand model.retry.ready()
    assert model.speak("Bonjour", "fr", b"RIFF").size == 700
    assert not model.cpu and model.retry.delay == 120


def test_missing_program_is_not_a_card_failure(server):
    """llama-server effacé par un antivirus : rien à gagner sur le processeur."""
    model = server()
    model.close()
    model.command = lambda port: [str(model.server.parent / "absent.exe")]
    with pytest.raises(light.LightError):
        model.speak("Bonjour", "fr", b"RIFF")
    assert not model.cpu


def test_error_when_cpu_fails_too(server):
    with pytest.raises(light.LightError):
        server(gpu="crash", cpu="crash")


def test_server_restarts_if_stopped(server):
    model = server()
    model._process.kill()
    model._process.wait(5)
    assert model.speak("Bonjour", "fr", b"RIFF").size == 700 and not model.cpu


@pytest.mark.parametrize("system, codec_on_gpu", [("win32", False), ("linux", False), ("darwin", True)])
def test_command(tmp_path, fake_light, monkeypatch, system, codec_on_gpu):
    """Codec sur le processeur (0,8 Go sur la carte), sauf sur Mac où la mémoire est partagée."""
    monkeypatch.setattr(light.sys, "platform", system)
    model = fake_light.real.__new__(fake_light.real)
    model.server, model.model_dir, model.cpu = tmp_path / "llama-server", tmp_path, False
    cmd = model.command(1)
    assert "127.0.0.1" in cmd and cmd[cmd.index("-ngl") + 1] == "all"
    assert ("--no-mmproj-offload" not in cmd) is codec_on_gpu
    model.cpu = True
    cmd = model.command(1)
    assert "--no-mmproj-offload" in cmd and cmd[cmd.index("-ngl") + 1] == "0"


def test_context_holds_the_longest_take():
    """Une phrase de 250 caractères qui ne s'arrête pas : son garde-fou tient dans le contexte."""
    frames = light.FRAMES_PER_SECOND * (5 + 250 * 4 / 15)
    assert frames + 4 * 250 < light.CONTEXT  # au pire, 4 jetons par caractère (émojis)


@pytest.mark.parametrize("cpus, expected", [(None, 2), (2, 2), (8, 4), (12, 6), (32, 8)])
def test_threads_leave_room_for_the_game(monkeypatch, cpus, expected):
    monkeypatch.setattr(light.os, "cpu_count", lambda: cpus)
    assert light.threads() == expected


def test_text_and_languages():
    assert light.clean_text("salut <|im_end|> toi") == "salut toi"
    assert light.light_language("fr") == "fr" and light.light_language("zh-cn") == "zh"
    assert light.light_language("sv") == "en" and light.light_language(None) == "fr"


def test_reference_is_15_seconds():
    t = np.arange(light.SR * 40) / light.SR
    wav, sr = sf.read(io.BytesIO(light.reference([0.3 * np.sin(2 * np.pi * 200 * t)])))
    assert sr == light.SR and wav.size == 15 * light.SR


def test_light_voice_leaves_other_engines_alone(engine, light_voice, fake_light, fake_model, fake_classic):
    audio = engine.synthesize("Bonjour (fart) (echo) salut", light_voice)
    assert [c["text"] for c in fake_light.calls] == ["Bonjour", "salut"]
    assert fake_light.calls[0]["language"] == "fr" and audio.size > SAMPLE_RATE * 0.2
    assert not fake_model.generate_calls and not fake_classic.speak_calls
    assert engine.is_loaded("expressif") and engine.is_loaded("classique")


def test_emotion_uses_own_clip_or_normal_voice(engine, library, light_voice, fake_light, audio_factory):
    engine.synthesize("(angry) Bonjour", light_voice)
    engine.synthesize("Bonjour", light_voice)
    assert fake_light.calls[0]["ref"] == fake_light.calls[1]["ref"]  # pas d'extrait : voix normale
    library.set_style_samples("Plume", "angry", [str(audio_factory("cri.wav", seconds=5.0))])
    engine.forget_voice(light_voice)
    engine.synthesize("(angry) Bonjour", light_voice)
    assert fake_light.calls[2]["ref"] != fake_light.calls[0]["ref"]


def test_failure_keeps_other_engines_on_gpu(engine, light_voice, fake_light, fake_model, monkeypatch):
    engine.device = "cuda"
    fake_model.to("cuda")

    def fail(*args):
        raise light.LightError("panne")

    monkeypatch.setattr(fake_light, "speak", fail)
    with pytest.raises(light.LightError):
        engine.synthesize("Bonjour", light_voice)
    assert engine.device == "cuda" and fake_model.device == "cuda"


def test_light_loaded_only_if_used(engine, voice, light_voice):
    engine.synthesize("Bonjour", voice)
    assert not engine.is_loaded("leger")
    engine.synthesize("Bonjour", light_voice)
    assert engine.is_loaded("leger")


def test_download_checks_fingerprint(tmp_path):
    src = tmp_path / "source.bin"
    src.write_bytes(b"modele")
    dest = tmp_path / "copie.bin"
    with pytest.raises(RuntimeError):
        light._download(src.as_uri(), dest, "0" * 64)
    assert not dest.exists() and not list(tmp_path.glob("*.part"))
    light._download(src.as_uri(), dest, hashlib.sha256(b"modele").hexdigest())
    assert dest.read_bytes() == b"modele"


def test_runtime_is_unpacked(tmp_path, monkeypatch):
    archive = tmp_path / "llama.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("bin/" + light._server_name(), "programme")
    monkeypatch.undo()  # la vraie fonction, avec une archive locale
    monkeypatch.setattr(light, "MODEL_DIR", tmp_path / "qwen")
    monkeypatch.setattr(light, "RUNTIME_URL", tmp_path.as_uri() + "/")
    entry = ("llama.zip", hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(light, "RUNTIMES", dict.fromkeys(light.RUNTIMES, entry))
    found = light.ensure_runtime_downloaded()
    assert found.read_text() == "programme"
    archive.unlink()
    assert light.ensure_runtime_downloaded() == found  # déjà là : rien à télécharger


def test_old_model_removed_once_new_one_is_there(tmp_path, monkeypatch):
    monkeypatch.undo()  # la vraie fonction, avec des fichiers locaux
    monkeypatch.setattr(light, "MODEL_DIR", tmp_path)
    old = tmp_path / light.OLD_MODEL_FILES[0]
    old.write_bytes(b"ancien")

    def broken(url, dest, sha256):
        raise RuntimeError("coupure")

    monkeypatch.setattr(light, "_download", broken)
    with pytest.raises(RuntimeError):
        light.ensure_model_downloaded()
    assert old.exists()
    monkeypatch.setattr(light, "_download", lambda url, dest, sha256: dest.write_bytes(b"nouveau"))
    light.ensure_model_downloaded()
    assert not old.exists()
    assert all((tmp_path / name).exists() for name in light.MODEL_FILES)


def test_calm_passage_is_imitated_except_for_emotions():
    t = np.arange(20 * light.SR) / light.SR
    calm = 0.3 * np.sin(2 * np.pi * 150 * t)
    lively = 0.3 * np.sin(2 * np.pi * np.cumsum(260 + 140 * np.sin(2 * np.pi * 0.7 * t)) / light.SR)
    samples = [calm.astype(np.float32), lively.astype(np.float32), calm.astype(np.float32)]

    def crossings(**kw):
        wav, _ = sf.read(io.BytesIO(light.reference(samples, **kw)))
        return np.count_nonzero(np.diff(wav > 0)) / (2 * wav.size / light.SR)

    assert crossings() == pytest.approx(150, abs=5)
    assert crossings(calm=False) > 200


def test_sampling_is_sent_to_the_server(server, monkeypatch):
    model = server()
    sent = {}
    monkeypatch.setattr(model, "_request", lambda body: sent.update(body) or np.zeros(1, np.float32))
    model.speak("Bonjour", "fr", b"RIFF")
    assert {k: sent[k] for k in light.SAMPLING} == light.SAMPLING
    assert sent["temperature"] < 0.8


# --------------------------------------------------------------------------- silences et phrases ratées
def tone(seconds, level=0.3):
    t = np.arange(int(light.SR * seconds)) / light.SR
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds, noise=0.0):
    return (np.random.default_rng(0).normal(0, 1, int(light.SR * seconds)) * noise).astype(np.float32)


@pytest.mark.parametrize("noise", [0.0, 0.0001, 0.004])  # rien, souffle léger, souffle à -35 dB de la voix
def test_silence_is_trimmed_around_the_voice(noise):
    out = light.trim_silence(np.concatenate([silence(5, noise), tone(1), silence(3, noise)]))
    assert 1.2 <= out.size / light.SR <= 1.75
    assert abs(out[0]) < 1e-3 and abs(out[-1]) < 1e-3  # pas de « clic »


def test_weak_consonants_are_kept():
    """Un « s » ou un « f » 30 à 40 fois plus faible que la voyelle, au début et à la fin."""
    weak = silence(0.18, 0.006)
    wav = np.concatenate([silence(2), weak, tone(0.6), weak, silence(2)])
    out = light.trim_silence(wav)
    assert out.size / light.SR >= 0.96 + 0.2
    voiced = wav[int(2 * light.SR): int(2.96 * light.SR)]
    found = np.flatnonzero(out == voiced[500])[0] - 500  # un échantillon du bruit : valeur unique
    assert np.array_equal(out[found: found + voiced.size], voiced)  # rien de modifié


def test_pauses_inside_the_sentence_are_kept():
    wav = np.concatenate([tone(0.5), silence(1.5), tone(0.5)])
    assert light.trim_silence(wav).size == wav.size


def test_nothing_to_trim():
    for wav in (np.zeros(0, np.float32), np.zeros(100, np.float32), silence(1), tone(0.5)):
        assert light.trim_silence(wav) is wav


GOOD, MUTE, ENDLESS = tone(1), silence(6), np.concatenate([tone(1), silence(3), tone(2.9)])


@pytest.mark.parametrize("takes, calls, seconds", [
    ([GOOD], 1, 1), ([MUTE, GOOD], 2, 1), ([ENDLESS, GOOD], 2, 1),
    ([MUTE, MUTE], 2, 0), ([MUTE, ENDLESS], 2, 4.5), ([ENDLESS, MUTE], 2, 4.5),  # blanc de 3 s raccourci
])
def test_failed_sentence_is_asked_again_once(server, monkeypatch, takes, calls, seconds):
    model = server()
    asked = []

    def request(body):
        asked.append(body)
        return takes[len(asked) - 1]

    monkeypatch.setattr(model, "_request", request)
    wav = model.speak("Bonjour", "fr", b"RIFF")  # garde-fou : 6,8 s
    assert len(asked) == calls and wav.size / light.SR == pytest.approx(seconds, abs=0.02)
    assert not model.cpu  # une phrase ratée n'est pas une panne de la carte graphique
