"""Variations de voix : « !tts (angry) texte »."""

import numpy as np
import pytest

from saumon_tts import styles
from saumon_tts.engine import SAMPLE_RATE

EMOTIONS = ["angry", "fear", "asmr", "happy", "sad", "surprised", "cry", "shout"]
EFFECTS = ["robot", "demon", "helium", "radio", "echo"]


def speech(seconds=1.5, sr=SAMPLE_RATE):
    """Signal voisé (fondamentale 140 Hz + harmoniques), proche d'une voix."""
    t = np.arange(int(sr * seconds)) / sr
    sig = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 12))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)
    return (0.3 * sig * env / np.abs(sig).max()).astype(np.float32)


def test_catalogue():
    assert [k for k, s in styles.STYLES.items() if s.emotion] == EMOTIONS
    assert [k for k, s in styles.STYLES.items() if not s.emotion] == EFFECTS


# --------------------------------------------------------------------------- analyse
@pytest.mark.parametrize("text,keys,rest", [
    ("(angry) Ce que la voix dit", ["angry"], "Ce que la voix dit"),
    ("(fear) Maman j'ai peur", ["fear"], "Maman j'ai peur"),
    ("(ASMR)   chut", ["asmr"], "chut"),
    ("(fear)(echo) au secours", ["fear", "echo"], "au secours"),
    ("(fear) (echo) au secours", ["fear", "echo"], "au secours"),
    ("(colère) grr", ["angry"], "grr"),
    ("(peur) ah", ["fear"], "ah"),
    ("(chuchote) psst", ["asmr"], "psst"),
    ("(triste) bof", ["sad"], "bof"),
    ("(robot) bip", ["robot"], "bip"),
    ("(angry)(angry) x", ["angry"], "x"),
    ("(lol) pas une variation", [], "(lol) pas une variation"),
    ("salut (angry) au milieu", [], "salut (angry) au milieu"),
    ("(angry)", ["angry"], ""),
])
def test_parse_styles(text, keys, rest):
    assert styles.parse_styles(text) == (keys, rest)


def test_parse_styles_limited_to_three():
    keys, rest = styles.parse_styles("(angry)(echo)(radio)(robot) hey")
    assert keys == ["angry", "echo", "radio"] and rest == "hey"


# --------------------------------------------------------------------------- texte et réglages
def test_exclaim_for_anger_and_shout():
    assert styles.exclaim("Tu as perdu.") == "Tu as perdu!"
    assert styles.exclaim("Arrête") == "Arrête!"
    assert styles.exclaim("Quoi ?") == "Quoi ?"
    assert styles.apply_text("Tu as perdu.", ["angry"]) == "Tu as perdu!"
    assert styles.apply_text("Tu as perdu.", ["shout"]) == "Tu as perdu!"


def test_other_emotions_do_not_rewrite_text():
    """Plus d'hésitations ou de « Oh ! » ajoutés : c'est le modèle qui joue l'émotion."""
    for key in ("fear", "asmr", "happy", "sad", "surprised", "cry"):
        assert styles.apply_text("Maman, j'ai peur.", [key]) == "Maman, j'ai peur."


def test_every_emotion_has_a_guide_and_intensity():
    for key in EMOTIONS:
        s = styles.STYLES[key]
        assert s.prompt and s.effect is None, key  # aucun traitement du son
        assert 0.25 <= s.exaggeration <= 2.0
    assert styles.STYLES["shout"].exaggeration > styles.STYLES["angry"].exaggeration
    assert styles.STYLES["asmr"].exaggeration < 0.5


def test_generation_params():
    assert styles.generation_params(0.7, 0.5, []) == {
        "exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.7, "actor_voice": 0.0}
    assert styles.generation_params(0.7, 0.8, ["robot"])["exaggeration"] == 0.8  # effet != émotion
    p = styles.generation_params(0.7, 0.5, ["angry"])
    assert p["exaggeration"] > 0.5 and p["temperature"] > 0.7 and p["cfg_weight"] < 0.5
    # avec l'extrait propre à la voix, on pousse un peu moins
    own = styles.generation_params(0.7, 0.5, ["angry"], "voice")
    assert 0.5 <= own["exaggeration"] < p["exaggeration"]
    # bornes
    b = styles.generation_params(5.0, 9.0, ["shout", "angry"])
    assert b["temperature"] == 1.2 and b["exaggeration"] <= 2.0


def test_effective_speed():
    assert styles.effective_speed(1.0, []) == 1.0
    assert styles.effective_speed(1.0, ["angry"]) == 1.0  # une émotion ne touche pas la vitesse
    assert styles.effective_speed(1.0, ["demon"]) < 1.0
    assert styles.effective_speed(3.0, ["helium"]) == 2.0


# --------------------------------------------------------------------------- effets
@pytest.mark.parametrize("key", EFFECTS)
def test_effects_produce_clean_audio(key):
    audio = speech()
    out = styles.apply_effects(audio, SAMPLE_RATE, [key])
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert 0 < np.abs(out).max() <= 1.0
    assert out.size >= audio.size * 0.95
    assert not np.allclose(out[: audio.size], audio)


@pytest.mark.parametrize("key", EMOTIONS)
def test_emotions_never_touch_the_sound(key):
    audio = speech()
    np.testing.assert_array_equal(styles.apply_effects(audio, SAMPLE_RATE, [key]), audio)


@pytest.mark.parametrize("key", EMOTIONS + EFFECTS)
def test_effects_handle_tiny_audio(key):
    out = styles.apply_effects(np.zeros(10, dtype=np.float32), SAMPLE_RATE, [key])
    assert np.isfinite(out).all()


def test_pitch_effects_move_pitch():
    audio = speech()

    def peak(x):
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(x.size, 1 / SAMPLE_RATE)
        band = (freqs > 50) & (freqs < 600)
        return freqs[band][np.argmax(spec[band])]

    assert peak(styles.helium_effect(audio, SAMPLE_RATE)) > peak(audio) * 1.3
    assert peak(styles.demon_effect(audio, SAMPLE_RATE)) < peak(audio) * 0.8


def test_echo_adds_tail():
    audio = speech(0.5)
    assert styles.echo_effect(audio, SAMPLE_RATE).size > audio.size + SAMPLE_RATE


def test_describe():
    assert styles.describe(["angry", "echo"]) == "énervée, écho"
    assert styles.describe([]) == ""


# --------------------------------------------------------------------------- découpage du message
def seg(text, initial=()):
    return [(s.styles, s.kind, s.value) for s in styles.segments(text, initial)]


def test_segments_plain():
    assert seg("salut") == [((), "text", "salut")]
    assert seg("salut", ["angry"]) == [(("angry",), "text", "salut")]


def test_segments_group_replaces_current():
    assert seg("(fear) a (angry) b") == [(("fear",), "text", "a"), (("angry",), "text", "b")]
    assert seg("(fear)(echo) a (angry) (radio) b") == [
        (("fear", "echo"), "text", "a"), (("angry", "radio"), "text", "b"),
    ]


def test_segments_normal_resets():
    assert seg("(fear) a (normal) b") == [(("fear",), "text", "a"), ((), "text", "b")]
    assert seg("(normal) (echo) a", ["fear"]) == [(("echo",), "text", "a")]


def test_segments_sound_does_not_break_group():
    assert seg("(angry) (fart) (echo) a") == [
        (("angry",), "sound", "fart"), (("angry", "echo"), "text", "a"),
    ]


def test_segments_unknown_tag_kept():
    assert seg("(lol) a (fear) b") == [((), "text", "(lol) a"), (("fear",), "text", "b")]


def test_normalize_inline():
    assert styles.normalize_inline("(Peur) a (PROUT)(normale) b").split() == [
        "(fear)", "a", "(fart)", "(normal)", "b",
    ]
    assert styles.normalize_inline("(lol)") == "(lol)"


def test_parse_styles_normal_and_sound():
    assert styles.parse_styles("(fear)(normal) a") == ([], "a")
    assert styles.parse_styles("(fart) (angry) a") == (["angry"], "(fart) a")


# --------------------------------------------------------------------------- voix et langue
@pytest.mark.parametrize("word,code", [
    ("en", "en"), ("anglais", "en"), ("English", "en"), ("chinois", "zh"), ("zh-cn", "zh"),
    ("mandarin", "zh"), ("Español", "es"), ("japonais", "ja"), ("hindi", "hi"), ("klingon", None),
])
def test_find_language(word, code):
    assert styles.find_language(word) == code


def test_classify_voice_and_lang():
    assert styles.classify("vox:Bob") == ("voice", "Bob")
    assert styles.classify("voix: Bob l'Éponge") == ("voice", "Bob l'Éponge")
    assert styles.classify("lang:anglais") == ("lang", "en")
    assert styles.classify("langue:klingon") == ("lang", "")  # inconnue : retirée, jamais lue
    assert styles.classify("lol:mdr") is None


def test_normalize_voice_and_lang():
    resolve = {"bob": "Bob", "truite": "Truite"}.get
    out = styles.normalize_inline("(vox:bob) a (vox:inconnue) b (lang:Anglais) c", lambda n: resolve(n.lower()))
    assert out.split() == ["(vox:Bob)", "a", "b", "(lang:en)", "c"]
    assert styles.normalize_inline("(vox:bob) a").split() == ["a"]  # sans résolveur : retirée


def test_segments_voice_and_lang():
    got = [(s.styles, s.kind, s.value, s.voice, s.lang)
           for s in styles.segments("(angry) a (vox:Bob) (lang:en) b (normal) c (fart) (vox:Truite) d")]
    assert got == [
        (("angry",), "text", "a", None, None),
        (("angry",), "text", "b", "Bob", "en"),
        ((), "text", "c", "Bob", "en"),
        ((), "sound", "fart", "Bob", "en"),
        ((), "text", "d", "Truite", "en"),
    ]


def test_parse_styles_keeps_voice_tags():
    assert styles.parse_styles("(vox:Bob)(angry) salut") == (["angry"], "(vox:Bob) salut")


def test_untag_drops_voice_and_lang():
    assert styles.untag("(vox:bob) salut (lang:en) (fart)").split() == ["salut", "fart"]
