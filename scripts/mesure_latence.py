"""Banc de mesure du délai entre une commande !tts et le premier son (outil de développement).

Rien ne tourne dans l'application : ce script se lance à la main (voir DEVELOPPEMENT.md,
« Mesurer la latence »). Il fait passer de vrais messages de chat par le même chemin que
MainWindow._handle_chat (CommandProcessor.process, puis SpeechQueue.add), avec une COPIE d'une
voix, dans un dossier temporaire désigné par SAUMON_TTS_HOME : réglages par défaut, aucune donnée
de l'utilisateur touchée. Les modèles déjà téléchargés sont pris dans data/models par un lien.

Il mesure le code d'un dossier au choix (--code) : la même commande compare deux versions
(par exemple une copie propre de main et la branche de travail). Il ne se sert que d'interfaces
présentes dans les deux.

Le son n'est pas joué : une sortie muette le « joue » en temps réel et note l'instant où le
premier échantillon non silencieux lui est remis. Le délai propre à la carte son (latence de
la sortie) s'y ajoute : il se mesure à part, avec du silence, par --sortie. Un enregistrement
en boucle de la vraie sortie serait plus juste ; il n'est pas fait ici.

Les traces ne contiennent ni texte de chat ni son : des noms de scénarios, des durées et des
compteurs. Horloge : time.perf_counter (monotone). Aucune synchronisation de la carte graphique.

Exemples, depuis le dossier de Saumon-TTS (Windows) :
    python\\python.exe scripts\\mesure_latence.py --sortie
    python\\python.exe scripts\\mesure_latence.py --code . --moteur leger --voix macron --courts 50
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np

SILENCE = 1e-4  # en dessous : silence

# Messages de chat (jamais écrits dans les résultats : seulement leur nom).
SHORT = [
    "salut tout le monde, bienvenue dans le stream",
    "gg bien joué pour ce boss",
    "tu peux refaire la même chose mais plus vite",
    "ahah trop drôle ce moment",
    "bonne soirée à tous et à demain",
]
SCENARIOS = {
    "moyen": "franchement ce boss est beaucoup trop dur pour moi je pense que je vais aller chercher une meilleure arme avant",
    "deux_phrases": "Franchement ce boss est impossible. Tu devrais essayer avec l'épée de feu, elle fait beaucoup plus de dégâts !",
    "long": ("Bon alors je vous raconte ma journée. Ce matin je me suis levé super tôt pour aller courir, et il pleuvait "
             "des cordes. Du coup je suis rentré trempé et j'ai raté mon bus. Au travail, mon chef m'a demandé de refaire "
             "tout le dossier de la semaine dernière. Heureusement que ce soir il y a le stream pour me changer les idées. "
             "Allez, bonne chance pour le boss final, on croit en toi !"),
    "emotion": "(angry) mais c'est pas possible de perdre comme ça",
    "effet": "(echo) bienvenue dans la grotte",
    "bruitage": "(fart) oups pardon",
    "anglais": "(lang:en) good game everyone, see you tomorrow",
}


# --------------------------------------------------------------------------- dossier isolé
def isolated_home(app: Path, voice: str, engine_code: str) -> tuple[Path, str]:
    """SAUMON_TTS_HOME temporaire : copie de la voix (moteur choisi), modèles par un lien."""
    home = Path(tempfile.mkdtemp(prefix="saumon-latence-"))
    sources = [d for d in (app / "config" / "voices").iterdir() if (d / "meta.json").is_file()]
    found = None
    for folder in sources:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if voice.casefold() in (folder.name.casefold(), str(meta.get("name", "")).casefold()):
            found = folder, meta
    if found is None:
        raise SystemExit(f"Voix introuvable : {voice}")
    folder, meta = found
    copy = home / "config" / "voices" / folder.name
    shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("originaux", "*.tmp"))
    meta["engine"] = engine_code
    (copy / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (home / "data").mkdir()
    link, target = home / "data" / "models", app / "data" / "models"
    if sys.platform == "win32":  # jonction : pas besoin des droits d'administrateur
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)
    return home, meta.get("name", folder.name)


def remove_home(home: Path) -> None:
    link = home / "data" / "models"
    try:
        if sys.platform == "win32":
            os.rmdir(link)  # retire la jonction, jamais les modèles
        else:
            link.unlink()
    except OSError:
        pass
    shutil.rmtree(home, ignore_errors=True)


# --------------------------------------------------------------------------- sortie muette
class Clock:
    """Pour chaque lecture, dans l'ordre : instant (perf_counter) où son premier et son dernier
    échantillon non silencieux partent vers la sortie."""

    def __init__(self):
        self.lock = threading.Lock()
        self.playbacks: list[dict] = []
        self.played_until = 0.0

    def new_playback(self) -> None:
        with self.lock:
            self.playbacks.append({"first": None, "last": None})

    def feed(self, audio, sr: int) -> float:
        now = time.perf_counter()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        with self.lock:
            start = max(now, self.played_until)
            loud = np.flatnonzero(np.abs(audio) > SILENCE)
            if loud.size and self.playbacks:
                current = self.playbacks[-1]
                if current["first"] is None:
                    current["first"] = start + loud[0] / sr
                current["last"] = start + loud[-1] / sr
            self.played_until = start + audio.size / sr
            return self.played_until


def fake_sounddevice(clock: Clock) -> types.ModuleType:
    """Remplace sounddevice : sd.play (lecture d'un seul tenant) et OutputStream à fonction de
    rappel (lecture progressive), en temps réel, sans son."""
    sd = types.ModuleType("sounddevice")
    state = {"stream": None}

    class _Played:
        def __init__(self, end):
            self.end, self.stopped = end, False

        @property
        def active(self):
            return not self.stopped and time.perf_counter() < self.end

    def play(audio, samplerate, device=None, **_):
        clock.new_playback()
        state["stream"] = _Played(clock.feed(audio, samplerate))

    def stop():
        if state["stream"] is not None:
            state["stream"].stopped = True
        clock.played_until = min(clock.played_until, time.perf_counter())

    class OutputStream:
        BLOCK = 0.01

        def __init__(self, samplerate=48000, channels=1, dtype="float32", device=None, callback=None, **_):
            self.samplerate, self.callback = samplerate, callback
            self.active, self.latency = False, 0.0

        def _run(self):
            frames = int(self.samplerate * self.BLOCK)
            nxt = time.perf_counter()
            while self.active:
                out = np.zeros((frames, 1), dtype=np.float32)
                self.callback(out, frames, None, None)
                clock.feed(out, self.samplerate)
                nxt += self.BLOCK
                time.sleep(max(0.0, nxt - time.perf_counter()))

        def start(self):
            clock.new_playback()
            self.active = True
            threading.Thread(target=self._run, daemon=True).start()

        def stop(self):
            time.sleep(max(0.0, clock.played_until - time.perf_counter()))
            self.active = False

        def abort(self):
            self.active = False

        def close(self):
            self.active = False

    sd.play, sd.stop, sd.OutputStream = play, stop, OutputStream
    sd.get_stream = lambda: state["stream"]
    sd.query_devices = lambda *a, **k: []
    sd.query_hostapis = lambda *a, **k: []
    return sd


# --------------------------------------------------------------------------- étapes chronométrées
class Steps:
    def __init__(self):
        self.times: list[tuple[str, float, float]] = []
        self.counts: dict[str, int] = {}

    def wrap(self, owner, name: str, label: str) -> None:
        fn = getattr(owner, name, None)
        if fn is None or getattr(fn, "_bench", False):
            return
        steps = self

        def timed(*args, **kwargs):
            t = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                steps.times.append((label, t, time.perf_counter()))

        timed._bench = True
        setattr(owner, name, timed)

    def mark(self, owner, name: str, label: str) -> None:
        """Instant d'entrée seulement (début d'une étape)."""
        fn = getattr(owner, name, None)
        if fn is None or getattr(fn, "_bench", False):
            return
        steps = self

        def marked(*args, **kwargs):
            t = time.perf_counter()
            steps.times.append((label, t, t))
            return fn(*args, **kwargs)

        marked._bench = True
        setattr(owner, name, marked)

    def between(self, t0: float, t1: float) -> list[tuple[str, float, float]]:
        return [(label, a, b) for label, a, b in self.times if t0 <= a <= t1]


def instrument(steps: Steps) -> None:
    from saumon_tts import engine, light, mix, player

    steps.mark(player.SpeechQueue, "_prepare", "début de la synthèse")
    steps.mark(engine.TTSEngine, "_back_to_card", "verrou du moteur obtenu")
    steps.wrap(engine.LightBackend, "ref", "préparation de la référence")
    steps.wrap(engine.ClassicBackend, "voice_latents", "préparation de la référence")
    steps.wrap(engine.ClassicBackend, "pitch", "hauteur de la voix")
    steps.wrap(engine.ExpressiveBackend, "emotion_cond", "préparation de la référence")
    steps.wrap(light.LightModel, "speak", "inférence")
    steps.wrap(engine, "upsample", "conversion 24 -> 48 kHz")
    steps.wrap(engine, "time_stretch", "vitesse")
    steps.wrap(mix, "assemble", "montage")
    steps.wrap(player.SpeechQueue, "_play", "lecture")
    real_take = light.good_take

    def counted_take(ask, limit, *args, **kwargs):
        def counted_ask():
            steps.counts["prises"] = steps.counts.get("prises", 0) + 1
            return ask()
        return real_take(counted_ask, limit, *args, **kwargs)

    light.good_take = counted_take
    try:
        from saumon_tts import classic

        steps.wrap(classic.ClassicModel, "speak", "inférence")
    except Exception:
        pass
    try:
        from saumon_tts import expressive

        steps.wrap(expressive.ExpressiveModel, "generate", "inférence")
    except Exception:
        pass


# --------------------------------------------------------------------------- mémoire
class Memory:
    """RAM : Python + enfants (llama-server), toutes les 0,1 s. Carte graphique : nvidia-smi pour
    toute la carte (0,25 s) et, sous Windows, la mémoire dédiée de chaque processus (compteur
    « GPU Process Memory », 1 s)."""

    def __init__(self):
        import psutil

        self.proc = psutil.Process()
        self.ram = 0
        self.ram_peak = 0
        self.gpu_total = 0
        self.gpu_total_peak = 0
        self.gpu_own = 0
        self.gpu_own_peak = 0
        self._stop = threading.Event()
        self._smi = shutil.which("nvidia-smi")
        threading.Thread(target=self._sample_ram, daemon=True).start()
        if self._smi:
            threading.Thread(target=self._sample_gpu, daemon=True).start()
        if sys.platform == "win32":
            threading.Thread(target=self._sample_own_gpu, daemon=True).start()

    MINE = ("nvidia-smi", "powershell", "conhost")  # relevés lancés par le banc lui-même : pas comptés

    def children(self) -> list:
        """Processus de l'appli (llama-server...), sans les relevés du banc."""
        try:
            return [c for c in self.proc.children(recursive=True)
                    if not c.name().lower().startswith(self.MINE)]
        except Exception:
            return []

    def pids(self) -> set[int]:
        return {self.proc.pid} | {c.pid for c in self.children()}

    def reset_peaks(self) -> None:
        self.ram_peak, self.gpu_total_peak, self.gpu_own_peak = self.ram, self.gpu_total, self.gpu_own

    def _sample_ram(self):
        while not self._stop.wait(0.1):
            try:
                total = self.proc.memory_info().rss
                for child in self.children():
                    try:
                        total += child.memory_info().rss
                    except Exception:
                        pass
                self.ram = total
                self.ram_peak = max(self.ram_peak, total)
            except Exception:
                pass

    def _sample_gpu(self):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        while not self._stop.wait(0.25):
            try:
                out = subprocess.run([self._smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5, creationflags=flags).stdout
                self.gpu_total = int(out.split()[0]) * 2**20
                self.gpu_total_peak = max(self.gpu_total_peak, self.gpu_total)
            except Exception:
                pass

    def _sample_own_gpu(self):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        script = ("$c = Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue; "
                  "$c.CounterSamples | ForEach-Object { $_.InstanceName + ' ' + [int64]$_.CookedValue }")
        while not self._stop.wait(1.0):
            try:
                out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True,
                                     text=True, timeout=10, creationflags=flags).stdout
                pids, used = self.pids(), 0
                for line in out.splitlines():
                    name, _, value = line.rpartition(" ")
                    if name.startswith("pid_") and int(name.split("_")[1]) in pids:
                        used += int(value)
                self.gpu_own = used
                self.gpu_own_peak = max(self.gpu_own_peak, used)
            except Exception:
                pass

    def detail(self) -> dict:
        """RAM de chaque processus au moment présent : rss (ensemble de travail sous Windows) et
        mémoire privée (ce que le processus a vraiment demandé)."""
        out = {}
        for p in [self.proc, *self.children()]:
            try:
                info = p.memory_info()
                private = getattr(info, "private", None)
                if private is None:
                    private = p.memory_full_info().uss
                name = "python" if p.pid == self.proc.pid else p.name()
                out[name] = {"rss_mio": round(info.rss / 2**20), "privee_mio": round(private / 2**20)}
            except Exception:
                pass
        return out

    def snapshot(self) -> dict:
        mib = lambda b: round(b / 2**20)  # noqa: E731
        return {"processus": self.detail(), "ram_mio": mib(self.ram), "ram_pic_mio": mib(self.ram_peak),
                "carte_entiere_mio": mib(self.gpu_total), "carte_entiere_pic_mio": mib(self.gpu_total_peak),
                "carte_appli_mio": mib(self.gpu_own), "carte_appli_pic_mio": mib(self.gpu_own_peak)}

    def stop(self):
        self._stop.set()


# --------------------------------------------------------------------------- simulation
def simulate(engine_mod, code: str, rtf: float, overhead: float) -> None:
    """--simule : le modèle est remplacé par un faux qui met `rtf` s de calcul par seconde de son,
    plus `overhead` s par morceau, et parle à 14 caractères par seconde. Pour vérifier le banc et
    la mécanique de la file ; ce n'est jamais une mesure du matériel."""
    from saumon_tts.engine import MemoryCache

    real = engine_mod.BACKENDS[code]

    class Simulated:
        vram_needed, needs_license, follows_card, patient = 0.0, False, False, False
        max_chars, own_errors = real.max_chars, ()

        def __init__(self, host):
            self.host, self.model, self.code = host, None, code
            self.cache = MemoryCache()

        def load(self):
            self.model = self.model or object()
            return self.model

        def unload(self):
            self.model = None

        def on_card(self):
            return False

        def to_cpu(self):
            pass

        def forget(self, folder):
            pass

        def close(self):
            pass

        def prepare(self, voice):
            self.load()

        def speak(self, voice, chunks, lang, keys, temperature):
            rng = np.random.default_rng(7)
            for chunk in chunks:
                seconds = len(chunk) / 14
                time.sleep(overhead + rtf * seconds)
                yield (0.1 * rng.standard_normal(int(engine_mod.SAMPLE_RATE * seconds))).astype(np.float32)

    engine_mod.BACKENDS[code] = Simulated


# --------------------------------------------------------------------------- mesures
def run(args) -> dict:
    code = Path(args.code).resolve()
    app = Path(args.appli).resolve()
    home, voice_name = isolated_home(app, args.voix, args.moteur)
    os.environ["SAUMON_TTS_HOME"] = str(home)
    os.environ["SAUMON_TTS_NO_UPDATE_CHECK"] = "1"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(code))
    clock = Clock()
    sys.modules["sounddevice"] = fake_sounddevice(clock)

    from saumon_tts import __version__
    from saumon_tts.chat_base import make_message
    from saumon_tts.commands import CommandProcessor
    from saumon_tts.config import load_config
    from saumon_tts.engine import TTSEngine
    from saumon_tts.player import SpeechQueue
    from saumon_tts.voices import VoiceLibrary

    if args.simule is not None:
        from saumon_tts import engine as engine_mod

        simulate(engine_mod, args.moteur, args.simule, args.surcout)
    steps = Steps()
    instrument(steps)
    memory = Memory()
    time.sleep(1.5)
    import saumon_tts

    if Path(saumon_tts.__file__).resolve().parent.parent != code:
        raise SystemExit(f"Le code chargé n'est pas celui demandé : {saumon_tts.__file__}")
    result: dict = {"moteur": args.moteur, "code": str(code), "simule": args.simule, "version": f"{__version__} ({_commit(code)})",
                    "mesures": [], "memoire": {"repos": memory.snapshot()}}
    config = load_config()  # réglages par défaut (dossier isolé)
    config["model"]["license_accepted"] = True
    # Limite de Twitch au lieu des 200 caractères par défaut : le scénario « long » en a besoin.
    config["tts"]["max_chars"] = 500
    library = VoiceLibrary()
    processor = CommandProcessor(lambda: config, library.names,
                                 lambda name: (v.language if (v := library.get(name)) else "fr"))
    engine = TTSEngine(config["model"].get("device", "auto"))
    engine.classic_allowed = True
    done = threading.Condition()
    finished = [0]  # messages terminés : lus (« idle ») ou abandonnés sur une erreur de synthèse

    def on_event(kind, text):
        if kind == "error":
            result.setdefault("erreurs", []).append(text[:200])
        if kind == "idle" or (kind == "error" and not text.startswith(tr_play)):
            with done:
                finished[0] += 1
                done.notify_all()

    from saumon_tts.i18n import tr

    tr_play = tr("Lecture audio impossible : {error}", error="").strip()  # suivie de « idle »
    queue = SpeechQueue(engine, library, lambda: config, on_event)
    t = time.perf_counter()
    engine.load([args.moteur])
    result["chargement_ms"] = ms(time.perf_counter() - t)
    time.sleep(1.0)
    result["memoire"]["apres_chargement"] = memory.snapshot()
    memory.reset_peaks()
    counter = [0]

    def send(scenario: str, text: str, wait: bool = True) -> dict:
        counter[0] += 1
        n = counter[0]
        msg = make_message("twitch", f"viewer{n}", f"Viewer{n}", f"!tts {text}", "bench", set())
        steps.counts.clear()
        t0 = time.perf_counter()
        req, reason = processor.process(msg)  # comme MainWindow._handle_chat
        t1 = time.perf_counter()
        if req is None:
            raise SystemExit(f"Message refusé ({scenario}) : {reason}")
        queue.add(req)
        row = {"id": n, "scenario": scenario, "caracteres": len(req.text), "t0": t0,
               "filtrage_ms": ms(t1 - t0)}
        if wait:
            finish(row)
        return row

    def finish(row: dict) -> None:
        with done:
            if not done.wait_for(lambda: finished[0] >= row["id"], 900):
                raise SystemExit("Pas de fin de lecture en 15 minutes")
        end = time.perf_counter()
        t0 = row.pop("t0")
        index = row["id"] - 1  # chaque message donne une lecture, dans l'ordre d'arrivée
        playback = clock.playbacks[index] if index < len(clock.playbacks) else {"first": None, "last": None}
        first = playback["first"]
        row["premier_son_ms"] = ms(first - t0) if first else None
        if index > 0 and first and clock.playbacks[index - 1]["last"]:
            row["blanc_apres_precedent_ms"] = ms(first - clock.playbacks[index - 1]["last"])
        row["fin_ms"] = ms(end - t0)
        detail: dict[str, list[int]] = {}
        starts: dict[str, float] = {}
        for label, a, b in steps.between(t0, end):
            if a == b:
                starts.setdefault(label, a)
            else:
                detail.setdefault(label, []).append(ms(b - a))
        if "début de la synthèse" in starts:
            row["attente_file_ms"] = ms(starts["début de la synthèse"] - t0)
            if "verrou du moteur obtenu" in starts:
                row["attente_verrou_ms"] = ms(starts["verrou du moteur obtenu"] - starts["début de la synthèse"])
        row["etapes_ms"] = detail
        inference = detail.get("inférence", [])
        if inference:
            row["premier_morceau_ms"] = inference[0]
        row["prises"] = steps.counts.get("prises")
        if first and playback["last"]:
            row["duree_son_ms"] = ms(playback["last"] - first)
        result["mesures"].append(row)
        print(f"{row['id']:4} {row['scenario']:14} premier son {row['premier_son_ms']} ms, fin {row['fin_ms']} ms",
              flush=True)
        time.sleep(args.pause)

    try:
        # Premier message après le chargement, puis scénarios variés, puis messages courts à chaud.
        phases = result["memoire"]["par_etape"] = []

        def phase(name):
            time.sleep(1.0)
            phases.append({"apres": name, **memory.snapshot()})

        send("premier_message", SHORT[0])
        phase("premier_message")
        for _ in range(args.series):
            for name, text in SCENARIOS.items():
                send(name, text)
                if args.memoire_detaillee:
                    phase(name)
        phase("scenarios")
        for i in range(args.relances):  # mémoire vide, fichiers d'analyse gardés : comme après une relance
            engine.forget_voice(library.get(voice_name))
            send("apres_relance", SHORT[(i + 1) % len(SHORT)])
        phase("relances")
        for i in range(args.courts):
            send("court", SHORT[i % len(SHORT)])
        phase("courts")
        for _ in range(args.rafales):  # trois messages d'un coup
            rows = [send("rafale", SHORT[k], wait=False) for k in range(3)]
            for row in rows:
                finish(row)
        phase("rafales")
        result["memoire"]["messages"] = memory.snapshot()
        queue.shutdown()
        for code_name in list(engine.backends):
            if engine.is_loaded(code_name):
                engine._unload(code_name)
        engine.close()
        time.sleep(2.0)
        result["memoire"]["apres_vidage"] = memory.snapshot()
    finally:
        memory.stop()
        remove_home(home)
    result["resume"] = summary(result["mesures"])
    return result


def ms(seconds: float) -> int:
    return int(round(seconds * 1000))


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else float("nan")


def summary(rows) -> dict:
    out = {}
    for name in sorted({r["scenario"] for r in rows}):
        values = [r["premier_son_ms"] for r in rows if r["scenario"] == name and r["premier_son_ms"] is not None]
        if values:
            out[name] = {"n": len(values), "mediane_ms": round(statistics.median(values)),
                         "p95_ms": round(percentile(values, 95)), "min_ms": min(values), "max_ms": max(values)}
    return out


def _commit(code: Path) -> str:
    """Commit du code mesuré, s'il est dans son propre dépôt (une copie par git archive n'en a pas)."""
    if not (code / ".git").exists():
        return "copie sans dépôt"
    try:
        return subprocess.run(["git", "-C", str(code), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "?"
    except Exception:
        return "?"


def measure_output(repeats: int = 5) -> dict:
    """Délai de la vraie sortie audio, avec du silence : ouverture et latence annoncée."""
    import sounddevice as sd

    silence = np.zeros(int(48000 * 0.3), dtype=np.float32)
    out: dict = {"play_ouverture_ms": [], "flux_ouverture_ms": [], "latence_annoncee_ms": {}}
    for _ in range(repeats):
        t = time.perf_counter()
        sd.play(silence, 48000)
        out["play_ouverture_ms"].append(ms(time.perf_counter() - t))
        out["latence_annoncee_ms"]["play"] = ms(sd.get_stream().latency)
        sd.wait()
        time.sleep(0.3)
    for _ in range(repeats):
        t = time.perf_counter()
        stream = sd.OutputStream(samplerate=48000, channels=1, dtype="float32",
                                 callback=lambda o, f, ti, st: o.fill(0))
        stream.start()
        out["flux_ouverture_ms"].append(ms(time.perf_counter() - t))
        out["latence_annoncee_ms"]["flux"] = ms(stream.latency)
        time.sleep(0.3)
        stream.stop()
        stream.close()
        time.sleep(0.3)
    try:
        out["systeme"] = sd.query_hostapis(sd.query_devices(kind="output")["hostapi"])["name"]
    except Exception:
        out["systeme"] = "?"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", default=str(Path(__file__).resolve().parent.parent),
                        help="dossier du code de Saumon-TTS à mesurer (défaut : celui de ce script)")
    parser.add_argument("--appli", default=".", help="dossier de Saumon-TTS où sont les voix et les modèles")
    parser.add_argument("--moteur", choices=("leger", "classique", "expressif"))
    parser.add_argument("--voix", help="nom d'une voix existante (copiée, jamais modifiée)")
    parser.add_argument("--courts", type=int, default=50, help="messages courts à chaud (défaut 50)")
    parser.add_argument("--series", type=int, default=1, help="passages des scénarios variés (défaut 1)")
    parser.add_argument("--rafales", type=int, default=2, help="rafales de 3 messages (défaut 2)")
    parser.add_argument("--relances", type=int, default=3,
                        help="messages après avoir vidé la mémoire des analyses, comme après une relance (défaut 3)")
    parser.add_argument("--pause", type=float, default=1.0, help="pause entre deux messages, en s (défaut 1)")
    parser.add_argument("--memoire-detaillee", action="store_true",
                        help="mémoire relevée après chaque scénario varié (1 s de pause en plus chacun)")
    parser.add_argument("--sortie", action="store_true", help="mesure seulement la vraie sortie audio (silence)")
    parser.add_argument("--json", type=Path, help="fichier où écrire les résultats")
    parser.add_argument("--simule", type=float, metavar="RTF",
                        help="faux modèle : RTF s de calcul par seconde de son (aucun modèle chargé)")
    parser.add_argument("--surcout", type=float, default=0.2, help="avec --simule : s fixes par morceau (0,2)")
    args = parser.parse_args()
    if args.sortie:
        result = measure_output()
    else:
        if not (args.moteur and args.voix):
            parser.error("--moteur et --voix sont nécessaires")
        result = run(args)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    print(json.dumps(result.get("resume", result), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
