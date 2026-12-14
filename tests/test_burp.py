"""Rots : « (burp) ». Tirages reproductibles, vrais enregistrements fournis, aucun modèle chargé."""

import collections
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from saumon_tts import i18n, sounds, styles
from saumon_tts.commands import CommandProcessor
from saumon_tts.config import DEFAULT_CONFIG
from saumon_tts.engine import SAMPLE_RATE
from saumon_tts.manual import MAX_CHARS, build_manual
from saumon_tts.twitch_chat import ChatMessage

BURPS = sounds.BUILTIN_SOUNDS_DIR / "burp"


@pytest.fixture(autouse=True)
def fresh_history():
    sounds._memories.clear()
    yield
    sounds._memories.clear()
    i18n.set_language("fr")


@pytest.fixture
def user_burps(tmp_path, monkeypatch):
    """Dossier de l'utilisateur seul, sans les sons fournis."""
    monkeypatch.setattr(sounds, "BUILTIN_SOUNDS_DIR", tmp_path / "rien")
    monkeypatch.setattr(sounds, "USER_SOUNDS_DIR", tmp_path / "user")
    folder = tmp_path / "user" / "burp"
    folder.mkdir(parents=True)
    return folder


def process(text, **options):
    cfg = {"tts": {**DEFAULT_CONFIG["tts"], "default_voice": "Saumon", "user_cooldown_s": 0, **options}}
    proc = CommandProcessor(lambda: cfg, lambda: ["Saumon"])
    return proc.process(ChatMessage("marcel", "Marcel", text, "chan", {}))[0]


def tone(freq=110.0, seconds=0.5, sr=48000):
    t = np.arange(int(sr * seconds)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t) * np.hanning(t.size)).astype(np.float32)


# --------------------------------------------------------------------------- balises
@pytest.mark.parametrize("tag", ["burp", "belch", "rot", "roter", "BURP", "Roter", "bElCh"])
def test_aliases(tag):
    assert styles.classify(tag) == ("sound", "burp")
    assert process(f"!tts bonjour ({tag}) pardon").text == "bonjour (burp) pardon"


@pytest.mark.parametrize("text, expected", [
    ("!tts (burp)", "(burp)"),
    ("!tts (burp) (burp)", "(burp) (burp)"),
    ("!tts (angry) MAIS ENFIN (burp) pardon.", "(angry) MAIS ENFIN (burp) pardon."),
    ("!tts (echo) (burp)", "(echo) (burp)"),
    ("!tts (fart) (burp) je me sens mieux.", "(fart) (burp) je me sens mieux."),
    ("!tts (fear) Oh non (burp) (normal) ouf.", "(fear) Oh non (burp) (normal) ouf."),
])
def test_examples(text, expected):
    assert process(text).text == expected


def test_limit_shared_with_farts():
    text = process("!tts " + "(fart) (burp) " * 4).text
    assert text == "(fart) (burp) (fart) (burp) (fart)"


def test_not_counted_in_length():
    assert process("!tts (burp) abc def (burp) ghi", max_chars=7).text == "(burp) abc def (burp)"


def test_word_without_parentheses_is_spoken():
    assert [s.kind for s in styles.segments("le rot du burp")] == ["text"]


# --------------------------------------------------------------------------- dans le moteur
def test_alone_needs_no_speech(engine, fake_model, fake_light, fake_classic, voice):
    audio = engine.synthesize("(burp) (fart) (burp)", voice)
    assert fake_model.generate_calls == [] and fake_light.calls == [] and fake_classic.speak_calls == []
    assert audio.size > SAMPLE_RATE // 2


def test_tag_never_spoken(engine, fake_model, voice):
    engine.synthesize("(fart) bonjour (burp) (echo) excusez-moi (ROT) ouf", voice)
    assert [c["text"] for c in fake_model.generate_calls] == ["bonjour", "excusez-moi", "ouf"]


def test_effects_apply_but_not_emotions(engine, fake_model, voice, monkeypatch):
    burp = tone(seconds=0.4)
    monkeypatch.setitem(sounds.GENERATORS, "burp", lambda sr, rng, **options: burp.copy())
    plain = engine.synthesize("(burp)", voice)
    for emotion in (s.key for s in styles.STYLES.values() if s.emotion):
        np.testing.assert_array_equal(engine.synthesize(f"({emotion}) (burp)", voice), plain)
    for effect in (s.key for s in styles.STYLES.values() if not s.emotion):
        changed = engine.synthesize(f"({effect}) (burp)", voice)
        assert changed.size != plain.size or not np.allclose(changed, plain), effect
    np.testing.assert_array_equal(engine.synthesize("(echo) (normal) (burp)", voice), plain)


def test_normal_after_a_sound():
    """Le rot garde son écho, la suite redevient normale, au début comme au milieu du message."""
    for start in ("", "oh "):
        req = process(f"!tts {start}(echo) (burp) (normal) ouf")
        got = [(s.styles, s.value) for s in styles.segments(req.text)]
        assert got[-2:] == [(("echo",), "burp"), ((), "ouf")]


# --------------------------------------------------------------------------- enregistrements fournis
def test_builtin_burps_credited():
    files = sorted(BURPS.glob("*.ogg"))
    credits = (BURPS / "CREDITS.md").read_text(encoding="utf-8")
    rows = [line for line in credits.splitlines() if line.startswith("| voix")]
    assert len(files) >= 20 and len(rows) == len(files)
    for f in files:
        row = next(r for r in rows if f.name in r)
        sound_id = f.stem.rsplit("_", 1)[1]
        assert f"https://freesound.org/s/{sound_id}/" in row and "CC0 1.0" in row


@pytest.mark.parametrize("path", sorted(BURPS.glob("*.ogg")), ids=lambda p: p.stem)
def test_builtin_burp_is_clean(path):
    """Ni décalage, ni clic aux bords, ni blanc traînant au début ou à la fin."""
    audio, sr = sf.read(path)
    assert sr == SAMPLE_RATE and audio.ndim == 1
    assert 0.5 < np.abs(audio).max() < 0.95 and abs(audio.mean()) < 1e-3
    assert np.abs(audio[:8]).max() < 0.005 and np.abs(audio[-8:]).max() < 0.005
    active = np.flatnonzero(np.abs(audio) > 0.003)  # -50 dB : le son occupe tout le fichier
    assert active[0] < 0.06 * sr and audio.size - active[-1] < 0.12 * sr


def test_no_mains_hum_or_rumble():
    """Rien de notable sous 40 Hz (grondement, plosive)."""
    for path in BURPS.glob("*.ogg"):
        audio, sr = sf.read(path)
        power = np.abs(np.fft.rfft(audio)) ** 2
        low = power[np.fft.rfftfreq(audio.size, 1 / sr) < 40].sum() / power.sum()
        assert low < 0.01, path.name


# --------------------------------------------------------------------------- tirage
def draw(n, monkeypatch, double=None, triple=None, seed=2026, sr=24000, **options):
    """n rots à la suite, avec les enregistrements et la hauteur choisis pour chacun."""
    if double is not None:
        monkeypatch.setitem(sounds.KINDS, "burp",
                            replace(sounds.KINDS["burp"], double=double, triple=triple or 0.0))
    memory, rng, picked, factors = sounds.Memory(), np.random.default_rng(seed), [], []
    pick, variant = memory.pick, sounds._variant
    memory.pick = lambda *a, **k: picked.append(pick(*a, **k)) or picked[-1]
    monkeypatch.setattr(sounds, "_variant", lambda s, sr, rng, f: factors.append(f) or variant(s, sr, rng, f))
    audios, series = [], []
    for _ in range(n):
        before = len(picked)
        audios.append(sounds.burp(sr, rng, memory=memory, **options))
        series.append(picked[before:])
    return audios, series, factors


def test_statistics_over_1000_burps(monkeypatch):
    """1 000 tirages reproductibles : diversité, séries, bornes, saturation."""
    audios, series, factors = draw(1000, monkeypatch)
    for audio in audios:
        assert audio.dtype == np.float32 and np.isfinite(audio).all()
        assert 0.1 < np.abs(audio).max() <= 0.9001
        assert 0.2 * 24000 < audio.size < 8 * 24000
        assert abs(audio[0]) < 1e-3 and abs(audio[-1]) < 1e-3
    counts = collections.Counter(len(s) for s in series)
    assert set(counts) == {1, 2, 3}
    assert 70 <= counts[2] <= 130 and 8 <= counts[3] <= 35
    for s in series:  # une série : des enregistrements différents de la même personne
        assert len({x.source for x in s}) == 1 and len({x.path for x in s}) == len(s)
    assert min(factors) * 0.985 >= 0.93 and max(factors) * 1.015 <= 1.071 and np.std(factors) > 0.025
    assert len({(a.size, round(float(np.abs(a).sum()), 2)) for a in audios}) >= 995
    picked = [x.path for s in series for x in s]
    uses = collections.Counter(picked)
    assert set(uses) == set(sounds.sample_files("burp"))
    assert max(uses.values()) < 3 * len(picked) / len(uses)
    position = 0
    for s in series:  # un rot seul ne reprend aucun des cinq derniers enregistrements
        if len(s) == 1:
            assert s[0].path not in picked[max(0, position - 5):position]
        position += len(s)


def test_series_do_not_bring_back_recent_burps(monkeypatch):
    """Même avec les séries, limitées à quelques personnes, un rot ne revient pas tout de suite."""
    _, series, _ = draw(1000, monkeypatch)
    names = [x.path.name for s in series for x in s]
    last, gaps = {}, []
    for i, name in enumerate(names):
        if name in last:
            gaps.append(i - last[name])
        last[name] = i
    assert min(gaps) >= 5 and np.mean(np.array(gaps) < 22) < 0.02


def test_series_prefers_people_with_fresh_burps():
    def sample(person, i):
        return sounds.Sample(sounds.Path(f"voix{person}-{i}_x.ogg"), np.ones(10, np.float32), 0.5, 8.0)

    library = [sample(p, i) for p in ("01", "02") for i in (1, 2, 3)]
    memory = sounds.Memory()
    for s in library[:3]:
        memory.pick(library, np.random.default_rng(0), among=[s])
    found, size = memory.leaders(library, 2, 1.5)
    assert {s.source for s in found} == {"voix02"} and size == 2
    memory.pick(library, np.random.default_rng(0), among=[library[3]])
    assert memory.leaders(library, 3, 1.5)[1] == 2  # un double tout frais plutôt qu'un triple réchauffé
    assert memory.leaders(library, 2, 0.1) == ([], 1)


def test_series_gap(monkeypatch):
    audios, series, _ = draw(1, monkeypatch, double=0.0, triple=1.0)
    monkeypatch.setattr(sounds, "_variant", lambda s, sr, rng, f: np.full(2400, 0.5, np.float32))
    for seed in range(30):
        audio = sounds.burp(24000, np.random.default_rng(seed), memory=sounds.Memory())
        edges = np.flatnonzero(np.diff((audio == 0).astype(int)))
        gaps = (edges[1::2] - edges[::2]) / 24000
        assert len(gaps) == 2 and gaps.min() >= 0.149 and gaps.max() <= 0.601


def test_no_series_when_the_message_is_full(monkeypatch):
    _, series, _ = draw(20, monkeypatch, double=0.0, triple=1.0, extra=0)
    assert {len(s) for s in series} == {1}
    _, series, _ = draw(20, monkeypatch, double=0.0, triple=1.0, extra=1)
    assert {len(s) for s in series} == {2}


def test_volume_follows_the_voice(monkeypatch):
    audios, _, _ = draw(37, monkeypatch, double=0.0, target=-22.0, sr=SAMPLE_RATE)
    for audio in audios:
        assert sounds.loudness(audio, SAMPLE_RATE) < -20.4


def test_small_library(user_burps, monkeypatch):
    for n in range(1, 4):
        sf.write(str(user_burps / f"{n}.wav"), tone(90 + 20 * n), 48000)
        _, series, _ = draw(40, monkeypatch, double=0.5, triple=0.5)  # personnes inconnues : jamais de série
        chosen = [s[0].path for s in series if len(s) == 1]
        assert len(chosen) == 40 and set(chosen) == set(sounds.sample_files("burp"))
        if n > 1:
            assert all(a != b for a, b in zip(chosen, chosen[1:]))


# --------------------------------------------------------------------------- fichiers de l'utilisateur
def test_user_folder_created():
    assert (sounds.USER_SOUNDS_DIR / "burp").is_dir()


@pytest.mark.parametrize("name", ["rot.mp3", "rot.wav", "rot.ogg", "rot.flac"])
def test_user_formats(user_burps, audio_factory, name):
    audio_factory(name, seconds=1.0).rename(user_burps / name)
    (user_burps / "notes.txt").write_text("pas un son")
    assert [p.name for p in sounds.sample_files("burp")] == [name]
    assert sounds.burp(SAMPLE_RATE, np.random.default_rng(0)).size > 0.5 * SAMPLE_RATE


def test_user_burps_added_to_builtin():
    mine = sounds.USER_SOUNDS_DIR / "burp" / "le-mien.wav"
    sf.write(str(mine), tone(), 48000)
    try:
        files = sounds.sample_files("burp")
        assert mine in files and len(files) > 20
    finally:
        mine.unlink()


def test_broken_silent_and_invalid_files_skipped(user_burps):
    (user_burps / "a.mp3").write_bytes(b"pas du mp3")
    (user_burps / "b.wav").write_bytes(b"")
    sf.write(str(user_burps / "c.wav"), np.zeros(48000, np.float32), 48000)
    sf.write(str(user_burps / "d.wav"), np.full(48000, np.nan, np.float32), 48000, subtype="FLOAT")
    sf.write(str(user_burps / "e.wav"), tone(), 48000)
    for seed in range(30):
        audio = sounds.burp(SAMPLE_RATE, np.random.default_rng(seed))
        assert np.isfinite(audio).all() and np.abs(audio).max() > 0.2


def test_nothing_usable_keeps_the_message(user_burps, engine, fake_model, voice):
    (user_burps / "casse.mp3").write_bytes(b"pas du mp3")
    assert not sounds.burp(SAMPLE_RATE, np.random.default_rng(0)).any()
    audio = engine.synthesize("bonjour (burp) (echo) (burp) pardon", voice)
    assert [c["text"] for c in fake_model.generate_calls] == ["bonjour", "pardon"]
    assert np.isfinite(audio).all()
    assert engine.synthesize("(burp)", voice).size > 0


# --------------------------------------------------------------------------- pets et langues
def test_farts_and_burps_have_separate_memories():
    """Jouer des rots ne change rien au tirage des pets."""
    def fart_after(burps):
        sounds._memories.clear()
        for seed in range(burps):
            sounds.make_sound("burp", 24000, np.random.default_rng(seed))
        return sounds.make_sound("fart", 24000, np.random.default_rng(7))

    np.testing.assert_array_equal(fart_after(0), fart_after(3))


@pytest.mark.parametrize("lang", list(i18n.UI_LANGUAGES))
def test_manual_keeps_both_sounds(lang):
    i18n.set_language(lang)
    many = [f"Voix numéro {i} avec un nom long" for i in range(30)]
    cfg = {"tts": {**DEFAULT_CONFIG["tts"], "command": "!unecommandetreslongue"}}
    for voices in ([], ["Saumon"], many):
        text = build_manual(cfg, voices)
        assert len(text) <= MAX_CHARS and "(fart)" in text and "(burp)" in text
    cfg["tts"]["allow_styles"] = False
    assert "(burp)" not in build_manual(cfg, ["Saumon"])
    assert process("!tts salut (burp)").text == "salut (burp)"
