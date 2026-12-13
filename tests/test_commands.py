"""Analyse des commandes du chat : syntaxe, voix, permissions, filtres, cooldown."""

import copy

import pytest

from saumon_tts.commands import (
    CommandProcessor, clean_text, contains_banned, has_permission, strip_emotes,
)
from saumon_tts.config import DEFAULT_CONFIG
from saumon_tts.twitch_chat import ChatMessage, parse_privmsg

VOICES = ["Saumon", "Bob l'Éponge", "Truite"]


def msg(text, user="viewer", badges="", **tags):
    tags = {"badges": badges, **tags}
    return ChatMessage(user=user, display_name=user.capitalize(), text=text, channel="machaine", tags=tags)


@pytest.fixture
def cfg():
    c = copy.deepcopy(DEFAULT_CONFIG)
    c["tts"]["default_voice"] = "Saumon"
    c["tts"]["user_cooldown_s"] = 0
    return c


@pytest.fixture
def proc(cfg):
    return CommandProcessor(lambda: cfg, lambda: list(VOICES))


# --------------------------------------------------------------------------- syntaxe
def test_default_voice(proc):
    req, reason = proc.process(msg("!tts Salut le chat"))
    assert reason == ""
    assert req.voice == "Saumon" and req.text == "Salut le chat"
    assert req.user == "viewer" and req.display_name == "Viewer"


def test_choose_voice(proc):
    req, _ = proc.process(msg("!tts truite: coucou"))
    assert req.voice == "Truite" and req.text == "coucou"


@pytest.mark.parametrize("prefix", ["bob l'éponge", "BOB L'EPONGE", "Bob l'Eponge", "bob-l-eponge"])
def test_voice_name_ignores_case_and_accents(proc, prefix):
    req, _ = proc.process(msg(f"!tts {prefix}: hello"))
    assert req.voice == "Bob l'Éponge" and req.text == "hello"


def test_unknown_voice_keeps_whole_text(proc):
    req, _ = proc.process(msg("!tts attention: ceci est un test"))
    assert req.voice == "Saumon"
    assert req.text == "attention: ceci est un test"


def test_voice_choice_disabled(proc, cfg):
    cfg["tts"]["allow_voice_choice"] = False
    req, _ = proc.process(msg("!tts truite: coucou"))
    assert req.voice == "Saumon" and req.text == "truite: coucou"


def test_command_is_case_insensitive(proc):
    assert proc.process(msg("!TTS bonjour"))[0].text == "bonjour"


@pytest.mark.parametrize("text", ["bonjour", "!ttsx bonjour", "tts bonjour", "!tt bonjour", "", "!tts", "!tts    "])
def test_ignored_messages(proc, text):
    req, reason = proc.process(msg(text))
    assert req is None and reason == ""


def test_custom_command(proc, cfg):
    cfg["tts"]["command"] = "!parle"
    assert proc.process(msg("!tts salut"))[0] is None
    assert proc.process(msg("!parle salut"))[0].text == "salut"


def test_falls_back_to_first_voice_without_default(proc, cfg):
    cfg["tts"]["default_voice"] = ""
    assert proc.process(msg("!tts hey"))[0].voice == "Saumon"


def test_no_voice_at_all(cfg):
    p = CommandProcessor(lambda: cfg, lambda: [])
    cfg["tts"]["default_voice"] = ""
    req, reason = p.process(msg("!tts hey"))
    assert req is None and "aucune voix" in reason


def test_read_username(proc, cfg):
    cfg["tts"]["read_username"] = True
    assert proc.process(msg("!tts salut", user="marcel"))[0].text == "Marcel dit : salut"


# --------------------------------------------------------------------------- filtres
def test_max_chars_cuts_on_word(proc, cfg):
    cfg["tts"]["max_chars"] = 20
    req, _ = proc.process(msg("!tts " + "mot " * 30))
    assert len(req.text) <= 20 and not req.text.endswith(" ")
    assert req.text.split() == ["mot"] * len(req.text.split())


@pytest.mark.parametrize("text, expected", [
    ("大家好欢迎来到直播间今天我们一起玩游戏", "大家好欢迎来到直播间"),       # pas d'espace : devenait vide
    ("@bob 大家好欢迎来到直播间今天我们", "@bob 大家好欢迎"),
    ("a" + "bcdefghij" * 5, "abcdefghij"),
    ("salut " + "abcdefghij" * 5, "salut abcd"),
    ("salut " + "abcdefgh", "salut"),                              # mot normal : jamais coupé
    ("abcdefghi" + "é" + "fgh" * 5, "abcdefghi"),            # l'accent reste avec sa lettre
    ("abcdefgh👨‍👩‍👧" + "x" * 9, "abcdefgh"),
    ("(angry) " + "好" * 30, "(angry) " + "好" * 10),
])
def test_max_chars_with_long_words(proc, cfg, text, expected, monkeypatch):
    monkeypatch.setattr("saumon_tts.commands.clean_text", lambda t, c: " ".join(t.split()))
    cfg["tts"]["max_chars"] = 10
    req, _ = proc.process(msg("!tts " + text))
    assert req.text == expected


def test_max_chars_keeps_a_voice_tag_whole(cfg):
    cfg["tts"]["max_chars"] = 8
    proc = CommandProcessor(lambda: cfg, lambda: ["Le Saumon", "Truite"])
    req, _ = proc.process(msg("!tts salut (vox:le saumon) toi et les autres"))
    assert req.text == "salut (vox:Le Saumon)"


def test_nothing_left_after_the_cut(proc, cfg):
    cfg["tts"]["max_chars"] = 3
    assert proc.process(msg("!tts ... bonjour"))[0] is None


def test_non_latin_voice_chosen_in_chat(cfg):
    proc = CommandProcessor(lambda: cfg, lambda: ["Saumon", "Саша", "Миша"])
    cfg["tts"]["default_voice"] = "Saumon"
    assert proc.process(msg("!tts миша: привет"))[0].voice == "Миша"
    req, _ = proc.process(msg("!tts внимание: привет"))
    assert (req.voice, req.text) == ("Saumon", "внимание: привет")


def test_links_removed(proc):
    req, _ = proc.process(msg("!tts regarde https://exemple.com/x et www.site.fr et truc.tv/abc fin"))
    assert req.text == "regarde et et fin"


def test_links_kept_when_disabled(proc, cfg):
    cfg["tts"]["strip_links"] = False
    assert "https://exemple.com" in proc.process(msg("!tts https://exemple.com"))[0].text


def test_only_link_gives_nothing(proc):
    req, reason = proc.process(msg("!tts https://exemple.com"))
    assert req is None


def test_banned_words(proc, cfg):
    cfg["tts"]["banned_words"] = ["GrosMot"]
    req, reason = proc.process(msg("!tts tu es un grosmot"))
    assert req is None and "mot interdit" in reason


def test_repeated_chars_shortened():
    assert clean_text("ouiiiiiiiiii !!!!!!!", {}) == "ouiii !!!"


def test_contains_banned_ignores_empty_entries():
    assert not contains_banned("bonjour", ["", "  "])
    assert not contains_banned("BONJOUR", ["jour"]) and contains_banned("bon JOUR", ["jour"])


@pytest.mark.parametrize("word, text", [
    ("con", "quel con!"), ("con", "(con)"), ("con", "les cons"), ("con", "CÔN"), ("con", "c.o.n"), ("con", "c o n"),
    ("merde", "m3rde"), ("merde", "mer-de"), ("merde", "m e r d e"), ("merde", "meeerde"), ("merde", "mérdé"),
    ("merde", "mer\u200bde"), ("merde", "ｍｅｒｄｅ"), ("élève", "eleve"), ("eleve", "élève"), ("cœur", "coeur"),
    ("con*", "content"), ("*con", "faucon"), ("*jour*", "toujours"), ("ta gueule", "ta  gueule !"),
    ("peut-être", "peut être"), ("88", "oui 88"), ("f*ck", "f*ck you"), ("c++", "le c++"), ("笨蛋", "你是笨蛋吗"),
    ("바보", "바보야"), ("дурак", "ты ДУРАК"), ("غبي", "أنت غبي"), ("कुत्ता", "तू कुत्ता है"), ("😀", "a😀b"),
])
def test_banned(word, text):
    assert contains_banned(text, [word])


@pytest.mark.parametrize("word, text", [
    ("con", "content du contrat"), ("con", "faucon"), ("con", "c'est on"), ("sale", "la salle"), ("cul", "calcul"),
    ("es", "il a 35 ans"), ("88", "1988"), ("jour", "bonjour"), ("कर", "करना"), ("कर", "करा"), ("कर", "किर"),
    ("*", "bonjour"), ("**", "bonjour"), ("pute", "ordinateur"), ("merde", "mer de sable"), ("c++", "c'est bon"),
])
def test_not_banned(word, text):
    assert not contains_banned(text, [word])


def test_banned_is_fast_on_hostile_text():
    import time

    start = time.perf_counter()
    for text in ("a" * 500, "a-" * 250, "a." * 250 + "!", "-" * 500, "a " * 250, "4@a" * 160):
        contains_banned(text, ["aaaaaaaaaa", "*aba*", "ab ab ab", "aaab", "bonjour"])
    assert time.perf_counter() - start < 1


@pytest.mark.parametrize("name, read", [
    ("GrosMerdeux", False), ("xX_Merde_Xx", False), ("Merde59", False), ("M3rde", False), ("con59", False),
    ("Falcon", True), ("Constance", True), ("Marie", True),
])
def test_banned_name_is_not_read(proc, cfg, name, read):
    """Le message est lu, sans le pseudo."""
    cfg["tts"].update(banned_words=["merde", "con"], read_username=True)
    text = proc.process(msg("!tts bonjour", user=name))[0].text
    assert "bonjour" in text and (name.lower() in text.lower()) is read


def test_strip_emotes_positions():
    text = "!tts Kappa salut PogChamp"
    # Kappa = 5-9, PogChamp = 17-24
    assert strip_emotes(text, "25:5-9/88:17-24").split() == ["!tts", "salut"]
    assert strip_emotes(text, "") == text


def test_emotes_removed_from_real_message(proc):
    line = "@badges=;emotes=25:5-9,17-21 :v!v@v.tmi.twitch.tv PRIVMSG #machaine :!tts Kappa salut Kappa"
    req, _ = proc.process(parse_privmsg(line))
    assert req.text == "salut"


def test_emotes_kept_when_disabled(proc, cfg):
    cfg["tts"]["strip_emotes"] = False
    line = "@badges=;emotes=25:5-9 :v!v@v.tmi.twitch.tv PRIVMSG #machaine :!tts Kappa salut"
    assert proc.process(parse_privmsg(line))[0].text == "Kappa salut"


def test_emote_then_voice_choice(proc):
    line = "@badges=;emotes=25:13-17 :v!v@v.tmi.twitch.tv PRIVMSG #machaine :!tts truite: Kappa salut"
    req, _ = proc.process(parse_privmsg(line))
    assert req.voice == "Truite" and req.text == "salut"


# --------------------------------------------------------------------------- utilisateurs
def test_ignored_users(proc):
    req, reason = proc.process(msg("!tts spam", user="nightbot"))
    assert req is None and "ignoré" in reason


def test_ignored_users_case_insensitive(proc, cfg):
    cfg["tts"]["ignored_users"] = ["  MonBot "]
    assert proc.process(msg("!tts spam", user="monbot"))[0] is None


BADGES = {
    "viewer": ("", {}),
    "sub": ("subscriber/12", {"subscriber": "1"}),
    "founder": ("founder/0", {}),
    "vip": ("vip/1", {"vip": "1"}),
    "mod": ("moderator/1", {"mod": "1"}),
    "broadcaster": ("broadcaster/1", {}),
}
ALLOWED = {
    "everyone": {"viewer", "sub", "founder", "vip", "mod", "broadcaster"},
    "subscriber": {"sub", "founder", "vip", "mod", "broadcaster"},
    "vip": {"vip", "mod", "broadcaster"},
    "moderator": {"mod", "broadcaster"},
    "broadcaster": {"broadcaster"},
}


@pytest.mark.parametrize("level", list(ALLOWED))
@pytest.mark.parametrize("who", list(BADGES))
def test_permissions(level, who):
    badges, tags = BADGES[who]
    m = msg("!tts x", user=who, badges=badges, **tags)
    assert has_permission(m, level) == (who in ALLOWED[level])


def test_unknown_permission_level_denies():
    assert not has_permission(msg("x"), "n'importe quoi")


def test_channel_owner_is_broadcaster_without_badge():
    assert msg("x", user="machaine").is_broadcaster


def test_permission_refused_reason(proc, cfg):
    cfg["tts"]["permission"] = "moderator"
    req, reason = proc.process(msg("!tts hey"))
    assert req is None and "permission" in reason


# --------------------------------------------------------------------------- cooldown
def test_cooldown(proc, cfg, monkeypatch):
    cfg["tts"]["user_cooldown_s"] = 15
    now = [1000.0]
    monkeypatch.setattr("saumon_tts.commands.time.monotonic", lambda: now[0])
    assert proc.process(msg("!tts un"))[0]
    req, reason = proc.process(msg("!tts deux"))
    assert req is None and "cooldown" in reason
    assert proc.process(msg("!tts autre", user="autre"))[0]  # chacun son délai
    now[0] += 15.1
    assert proc.process(msg("!tts trois"))[0]


def test_cooldown_does_not_apply_to_mods(proc, cfg):
    cfg["tts"]["user_cooldown_s"] = 60
    for _ in range(3):
        assert proc.process(msg("!tts hey", badges="moderator/1", mod="1"))[0]


def test_ignored_message_does_not_start_cooldown(proc, cfg):
    cfg["tts"]["user_cooldown_s"] = 60
    cfg["tts"]["banned_words"] = ["zut"]
    assert proc.process(msg("!tts zut"))[0] is None
    assert proc.process(msg("!tts bonjour"))[0] is not None


# --------------------------------------------------------------------------- commande skip
def test_skip_command(proc):
    assert proc.is_skip(msg("!ttsskip", badges="moderator/1", mod="1"))
    assert proc.is_skip(msg("!TTSSKIP", user="machaine"))
    assert not proc.is_skip(msg("!ttsskip"))  # simple viewer
    assert not proc.is_skip(msg("!ttsskip maintenant", user="machaine"))


def test_skip_command_disabled(proc, cfg):
    cfg["tts"]["skip_command"] = ""
    assert not proc.is_skip(msg("", user="machaine"))


# --------------------------------------------------------------------------- variations
def test_style_tag(proc):
    req, _ = proc.process(msg("!tts (angry) Ce que la voix dit énervé"))
    assert req.styles == ["angry"] and req.text == "(angry) Ce que la voix dit énervé"
    assert req.voice == "Saumon"


def test_style_with_voice_either_order(proc):
    req, _ = proc.process(msg("!tts (fear) truite: Maman j'ai peur"))
    assert (req.voice, req.styles, req.text) == ("Truite", ["fear"], "(fear) Maman j'ai peur")
    req, _ = proc.process(msg("!tts truite: (asmr)(echo) chut"))
    assert (req.voice, req.styles, req.text) == ("Truite", ["asmr", "echo"], "(asmr) (echo) chut")


def test_french_alias_normalized(proc):
    req, _ = proc.process(msg("!tts (Colère) grr (prout) (NORMALE) ouf"))
    assert req.text == "(angry) grr (fart) (normal) ouf"


def test_unknown_tag_is_read(proc):
    req, _ = proc.process(msg("!tts (lol) salut"))
    assert req.styles == [] and req.text == "(lol) salut"


@pytest.mark.parametrize("text", ["!tts (angry)", "!tts (angry) (normal)", "!tts (fear) ..."])
def test_tags_alone_are_ignored(proc, text):
    req, _ = proc.process(msg(text))
    assert req is None


def test_styles_disabled(proc, cfg):
    cfg["tts"]["allow_styles"] = False
    req, _ = proc.process(msg("!tts (angry) salut (fart)"))
    assert req.styles == [] and req.text == "angry salut fart"


def test_no_style_by_default(proc):
    req, _ = proc.process(msg("!tts salut"))
    assert req.styles == [] and req.text == "salut"


def test_user_example(proc):
    """L'exemple donné : plusieurs voix et pets dans un seul message."""
    from saumon_tts.styles import segments

    req, _ = proc.process(msg(
        "!tts (fear) J'ai peur, j'ai mal au ventre, je ne sais pas ce qui m'arrive (fart) "
        "(angry) Attaque à la bombe ! (fart) (fart) (normal) cela m'a fait du bien"
    ))
    assert req.styles == ["fear", "angry"]
    got = [(s.styles, s.kind, s.value) for s in segments(req.text)]
    assert got == [
        (("fear",), "text", "J'ai peur, j'ai mal au ventre, je ne sais pas ce qui m'arrive"),
        (("fear",), "sound", "fart"),
        (("angry",), "text", "Attaque à la bombe !"),
        (("angry",), "sound", "fart"),
        (("angry",), "sound", "fart"),
        ((), "text", "cela m'a fait du bien"),
    ]


def test_fart_anywhere(proc):
    req, _ = proc.process(msg("!tts pardon (PROUT) c'était pas moi"))
    assert req.text == "pardon (fart) c'était pas moi" and req.styles == []
    req, _ = proc.process(msg("!tts (fart)"))
    assert req.text == "(fart)"
    req, _ = proc.process(msg("!tts (fart)(angry) oups"))
    assert req.styles == ["angry"] and req.text == "(angry) (fart) oups"


def test_fart_limited(proc):
    req, _ = proc.process(msg("!tts " + "(fart) " * 9))
    assert req.text.count("(fart)") == 5


def test_tags_not_counted_in_length(proc, cfg):
    cfg["tts"]["max_chars"] = 10
    req, _ = proc.process(msg("!tts (fart) (angry) abc def ghi jkl"))
    assert req.text == "(angry) (fart) abc def"


def test_username_read_with_normal_voice(proc, cfg):
    from saumon_tts.styles import segments

    cfg["tts"]["read_username"] = True
    req, _ = proc.process(msg("!tts (angry) grr"))
    assert [s.styles for s in segments(req.text)] == [(), ("angry",)]


# --------------------------------------------------------------------------- voix et langue en cours de message
def test_vox_and_lang_tags(proc):
    from saumon_tts.styles import segments

    req, _ = proc.process(msg("!tts (vox:truite)(angry) salut (vox:BOB L'EPONGE) (lang:anglais) hello"))
    assert req.voice == "Saumon"
    assert req.text == "(angry) (vox:Truite) salut (vox:Bob l'Éponge) (lang:en) hello"
    got = [(s.styles, s.value, s.voice, s.lang) for s in segments(req.text)]
    assert got == [(("angry",), "salut", "Truite", None), (("angry",), "hello", "Bob l'Éponge", "en")]


def test_unknown_voice_or_lang_not_read(proc):
    req, _ = proc.process(msg("!tts (vox:inconnue) salut (lang:klingon) ça va"))
    assert req.text == "salut ça va"
    req, _ = proc.process(msg("!tts (vox:inconnue) salut"))
    assert req.text == "salut"


def test_old_voice_syntax_still_works(proc):
    req, _ = proc.process(msg("!tts truite: (lang:en) hello"))
    assert req.voice == "Truite" and req.text == "(lang:en) hello"


def test_vox_disabled_with_voice_choice(proc, cfg):
    cfg["tts"]["allow_voice_choice"] = False
    req, _ = proc.process(msg("!tts (vox:truite) salut"))
    assert req.voice == "Saumon" and req.text == "salut"


def test_vox_tag_alone_ignored(proc):
    assert proc.process(msg("!tts (vox:truite) (lang:en)"))[0] is None
