"""Création de voix depuis des mp3 et bibliothèque de voix."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from saumon_tts.audio_io import load_mono, prepare_sample
from saumon_tts.voices import MIN_TOTAL_SECONDS, VoiceLibrary, find_name, folder_name, slugify, voice_key


# --------------------------------------------------------------------------- audio
@pytest.mark.parametrize("name", ["a.mp3", "a.wav", "a.flac", "a.ogg"])
def test_load_formats(audio_factory, name):
    path = audio_factory(name, seconds=2.0)
    audio = load_mono(str(path), 22050)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert abs(len(audio) / 22050 - 2.0) < 0.1  # le mp3 peut ajouter quelques ms


def test_load_resamples_and_mixes_to_mono(audio_factory):
    path = audio_factory("s.wav", seconds=1.0, sr=48000, channels=2)
    assert len(load_mono(str(path), 16000)) == 16000


def test_prepare_sample_trims_and_normalizes(audio_factory, tmp_path):
    src = audio_factory("s.mp3", seconds=3.0, silence=2.0, amplitude=0.05)
    dst = tmp_path / "out.wav"
    duration = prepare_sample(str(src), str(dst))
    data, sr = sf.read(str(dst))
    assert sr == 24000
    assert 2.8 < duration < 3.4  # silences retirés
    assert 0.85 < np.abs(data).max() <= 0.91  # normalisé à 0,9
    assert sf.info(str(dst)).subtype == "PCM_16"


def test_prepare_sample_max_length(audio_factory, tmp_path):
    src = audio_factory("long.wav", seconds=12.0)
    assert prepare_sample(str(src), str(tmp_path / "o.wav"), max_seconds=5) == pytest.approx(5.0, abs=0.01)


def test_prepare_sample_silence_only(tmp_path):
    src = tmp_path / "silence.wav"
    sf.write(str(src), np.zeros(22050, dtype=np.float32), 22050)
    duration = prepare_sample(str(src), str(tmp_path / "o.wav"))
    assert duration >= 0  # pas de division par zéro


def test_unreadable_file(tmp_path):
    bad = tmp_path / "pas_un_son.mp3"
    bad.write_bytes(b"ceci n'est pas un mp3")
    with pytest.raises(Exception, match="illisible"):
        load_mono(str(bad), 22050)


# --------------------------------------------------------------------------- noms
@pytest.mark.parametrize("name,slug", [
    ("Saumon", "saumon"),
    ("Bob l'Éponge", "bob_l_eponge"),
    ("  Ça va ?  ", "ca_va"),
    ("🐟🐟", "voix"),
])
def test_slugify(name, slug):
    assert slugify(name) == slug


@pytest.mark.parametrize("a, b, same", [
    ("Bob l'Éponge", "bob l'eponge", True), ("Bob 🐟", "bob", True), ("Саша", "САША", True),
    ("Саша", "Миша", False), ("小明", "小红", False), ("Йод", "Иод", False), ("की", "का", False),
    ("علي", "عمر", False), ("🐟🐟", "🦊", False), ("🐟", "🐟 ", True), ("Voix", "Саша", False),
])
def test_voice_key(a, b, same):
    assert (voice_key(a) == voice_key(b)) is same


@pytest.mark.parametrize("name", ["Saumon", "Bob l'Éponge", "  Ça va ?  ", "Bob 🐟", "DJ 2000"])
def test_latin_folders_keep_their_usual_name(name):
    assert folder_name(name) == slugify(name)


def test_find_name():
    names = ["Saumon", "Саша", "Миша", "Bob Ω", "Voix"]
    assert find_name(names, " саша ") == "Саша" and find_name(names, "МИША") == "Миша"
    assert find_name(names, "bob") == "Bob Ω"  # comme avant
    assert find_name(names, "привет") is None  # désignait la première voix non latine
    assert find_name(names, "voix") == "Voix" and find_name(names[:3], "voix") is None
    assert find_name(["Bob Ω", "Bob Б"], "bob") is None


# --------------------------------------------------------------------------- bibliothèque
def test_non_latin_voices_live_side_by_side(library, audio_factory):
    src = [str(audio_factory())]
    made = [library.create(n, src, "ru", consent=True) for n in ("Саша", "Миша", "小明")]
    assert len({v.folder for v in made}) == 3
    assert all(v.folder.name.isascii() for v in made)
    with pytest.raises(ValueError, match="existe"):
        library.create("САША", src, "ru", consent=True)
    library.delete("Саша")
    assert library.names() == ["Миша", "小明"] and all(v.folder.exists() for v in made[1:])


def test_existing_non_latin_folder_keeps_its_name(library, audio_factory):
    """Voix créée par une version précédente, dans « voix »."""
    src = [str(audio_factory())]
    old = library.create("Саша", src, "ru", consent=True)
    old.folder.rename(library.root / "voix")
    new = library.create("Миша", src, "ru", consent=True)
    assert library.get("Саша").folder.name == "voix"
    library.delete("Миша")
    assert library.get("Саша").folder.is_dir() and not new.folder.exists()


def test_create_voice(library, audio_factory):
    files = [str(audio_factory("a.mp3", seconds=4)), str(audio_factory("b.wav", seconds=5))]
    v = library.create("  Le Saumon  ", files, "fr", consent=True)
    assert v.name == "Le Saumon"
    assert v.samples == ["sample_01.wav", "sample_02.wav"]
    assert v.duration == pytest.approx(9, abs=0.3)
    assert v.consent is True
    meta = json.loads((v.folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["name"] == "Le Saumon" and meta["language"] == "fr" and "folder" not in meta
    assert all((v.folder / s).exists() for s in v.samples)


def test_list_and_get(library, audio_factory):
    for name in ["Zèbre", "alpha", "Milieu"]:
        library.create(name, [str(audio_factory())], "fr", consent=True)
    assert library.names() == ["alpha", "Milieu", "Zèbre"]
    assert library.get("ZEBRE").name == "Zèbre"
    assert library.get("inconnue") is None


def test_reload_from_disk(library, audio_factory, tmp_path):
    library.create("Saumon", [str(audio_factory())], "en", consent=True)
    again = VoiceLibrary(tmp_path / "voices")
    v = again.get("saumon")
    assert v.language == "en" and v.sample_paths[0].endswith("sample_01.wav")


def test_consent_required(library, audio_factory):
    with pytest.raises(ValueError, match="accord"):
        library.create("X", [str(audio_factory())], "fr", consent=False)
    assert library.names() == []


@pytest.mark.parametrize("name,err", [("", "nom"), ("   ", "nom"), ("a:b", ":")])
def test_invalid_names(library, audio_factory, name, err):
    with pytest.raises(ValueError, match=err):
        library.create(name, [str(audio_factory())], "fr", consent=True)


def test_no_files(library):
    with pytest.raises(ValueError, match="fichier"):
        library.create("X", [], "fr", consent=True)


def test_duplicate_name(library, audio_factory):
    library.create("Saumon", [str(audio_factory())], "fr", consent=True)
    with pytest.raises(ValueError, match="existe"):
        library.create("SAUMON", [str(audio_factory())], "fr", consent=True)


def test_too_short_is_cleaned_up(library, audio_factory):
    with pytest.raises(ValueError, match="trop court"):
        library.create("Court", [str(audio_factory(seconds=MIN_TOTAL_SECONDS / 2))], "fr", consent=True)
    assert library.names() == []
    assert list(library.root.iterdir()) == []


def test_bad_file_is_cleaned_up(library, tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"nope")
    with pytest.raises(Exception):
        library.create("Cassé", [str(bad)], "fr", consent=True)
    assert list(library.root.iterdir()) == []


def test_slug_collision_gets_new_folder(library, audio_factory):
    a = library.create("Ça va", [str(audio_factory())], "fr", consent=True)
    # même dossier "ca_va" mais nom différent ? impossible via get (même slug) :
    # on simule un dossier déjà pris par une autre voix
    (library.root / "truite").mkdir()
    (library.root / "truite" / "meta.json").write_text(json.dumps({"name": "Autre"}))
    b = library.create("Truite", [str(audio_factory())], "fr", consent=True)
    assert a.folder.name == "ca_va" and b.folder.name == "truite_2"


def test_delete(library, audio_factory):
    v = library.create("Saumon", [str(audio_factory())], "fr", consent=True)
    library.delete("saumon")
    assert not v.folder.exists() and library.names() == []
    library.delete("inexistante")  # ne plante pas


def test_update_language(library, voice):
    library.update_language("Saumon", "en")
    assert library.get("Saumon").language == "en"


def test_corrupted_meta_is_skipped(library, voice):
    (library.root / "cassee").mkdir()
    (library.root / "cassee" / "meta.json").write_text("{oups", encoding="utf-8")
    assert library.names() == ["Saumon"]


# --------------------------------------------------------------------------- extraits d'émotion
def test_style_samples_roundtrip(library, voice, audio_factory):
    assert voice.styles_with_samples() == []
    total = library.set_style_samples("Saumon", "fear", [str(audio_factory("peur.mp3", seconds=4))])
    assert total > 3
    v = library.get("Saumon")
    assert v.styles_with_samples() == ["fear"] and len(v.style_samples("fear")) == 1
    library.set_style_samples("Saumon", "fear", [str(audio_factory("a.wav", seconds=3)),
                                                 str(audio_factory("b.wav", seconds=3))])
    assert len(v.style_samples("fear")) == 2  # remplacé, pas ajouté
    library.remove_style_samples("Saumon", "fear")
    assert v.styles_with_samples() == []


def test_style_sample_too_short_keeps_old(library, voice, audio_factory):
    library.set_style_samples("Saumon", "angry", [str(audio_factory("ok.wav", seconds=4))])
    with pytest.raises(ValueError, match="trop court"):
        library.set_style_samples("Saumon", "angry", [str(audio_factory("court.wav", seconds=1))])
    assert len(library.get("Saumon").style_samples("angry")) == 1


def test_style_samples_unknown_voice(library):
    with pytest.raises(ValueError):
        library.set_style_samples("Inconnue", "angry", ["x.wav"])


# --------------------------------------------------------------------------- suppression complète
def test_delete_leaves_nothing_and_name_is_reusable(tmp_path, audio_factory, engine, fake_model):
    """Après suppression, rien ne reste : on recrée la voix sous le même nom, sans la renommer."""
    root = tmp_path / "home" / "config" / "voices"
    legacy = tmp_path / "home" / "data" / "voices"
    library = VoiceLibrary(root)
    assert library.legacy_root == legacy
    v = library.create("Saumon", [str(audio_factory())], "fr", consent=True, engine="expressif")
    engine.prepare_voice(v)
    assert v.cond_path.exists()
    library.set_style_samples("Saumon", "angry", [str(audio_factory("colere.wav", seconds=3.0))])
    (root / "saumon" / "styles" / "angry" / "latents.pt").write_bytes(b"cache")
    (root / "saumon.tmp").mkdir()                    # reste d'une opération interrompue
    (legacy / "saumon").mkdir(parents=True)          # ancienne copie (≤ 0.2.0)
    (legacy / "saumon" / "meta.json").write_text(json.dumps({"name": "Saumon"}))

    engine.forget_voice(v)
    library.delete("SAUMON")
    assert sorted(p.name for p in root.iterdir()) == []
    assert not (legacy / "saumon").exists()
    assert library.names() == [] and len(engine.backends["expressif"].conds) == 0

    calls = len(fake_model.analyze_calls)
    v2 = library.create("Saumon", [str(audio_factory("autre.wav", seconds=7.0))], "fr", consent=True,
                        engine="expressif")
    assert v2.folder == root / "saumon"              # même dossier, pas de « saumon_2 »
    assert v2.styles_with_samples() == [] and not v2.cond_path.exists()
    engine.prepare_voice(v2)
    assert len(fake_model.analyze_calls) == calls + 1  # nouvelle analyse, pas l'ancien cache


def test_delete_classic_voice_leaves_nothing(tmp_path, audio_factory, engine, fake_classic):
    """Moteur classique : le cache XTTS (latents.pt) disparaît aussi, la voix recréée est réanalysée."""
    library = VoiceLibrary(tmp_path / "home" / "config" / "voices")
    v = library.create("Gadget", [str(audio_factory())], "fr", consent=True, engine="classique")
    engine.prepare_voice(v)
    assert v.latents_path.exists()
    engine.forget_voice(v)
    library.delete("Gadget")
    assert list(library.root.iterdir()) == [] and len(engine.backends["classique"].latents) == 0
    v2 = library.create("Gadget", [str(audio_factory("autre.wav", seconds=7.0))], "fr", consent=True, engine="classique")
    assert v2.folder.name == "gadget" and not v2.latents_path.exists()
    engine.prepare_voice(v2)
    assert len(fake_classic.latent_calls) == 2


def test_delete_also_removes_same_name_duplicates(library, audio_factory):
    library.create("Saumon", [str(audio_factory())], "fr", consent=True)
    dup = library.root / "saumon_2"
    dup.mkdir()
    (dup / "meta.json").write_text(json.dumps({"name": "saumon"}))
    other = library.create("Saumon fumé", [str(audio_factory())], "fr", consent=True)
    library.delete("Saumon")
    assert not dup.exists() and not (library.root / "saumon").exists()
    assert library.names() == ["Saumon fumé"] and other.folder.exists()


def test_leftover_folder_without_meta_is_reused(library, audio_factory):
    stale = library.root / "saumon"
    stale.mkdir()
    (stale / "latents.pt").write_bytes(b"vieux cache")
    (stale / "sample_01.wav").write_bytes(b"vieux")
    v = library.create("Saumon", [str(audio_factory())], "fr", consent=True)
    assert v.folder == stale
    assert sorted(p.name for p in stale.iterdir()) == ["meta.json", "sample_01.wav"]


def test_delete_read_only_files(library, audio_factory):
    import os
    import stat

    v = library.create("Saumon", [str(audio_factory())], "fr", consent=True)
    for f in v.folder.iterdir():
        os.chmod(f, stat.S_IREAD)
    library.delete("Saumon")
    assert not v.folder.exists()


def test_delete_reports_what_could_not_be_removed(library, audio_factory, monkeypatch):
    import saumon_tts.voices as voices_mod

    library.create("Saumon", [str(audio_factory())], "fr", consent=True)
    monkeypatch.setattr(voices_mod, "remove_tree", lambda path: False)
    with pytest.raises(OSError, match="Saumon"):
        library.delete("Saumon")


def test_delete_unknown_voice_is_harmless(library):
    library.delete("Inconnue")
    assert library.names() == []


# --------------------------------------------------------------------------- fiche abîmée
@pytest.mark.parametrize("content", [b"", b'{"name": "Sau', b"\xff\xfe\x00", b"[]", b'{"language": "fr"}',
                                     b'{"name": "Saumon", "samples": null}', b'{"name": 3}'])
def test_damaged_voice_is_reported_and_others_still_work(library, audio_factory, voice, content):
    other = library.create("Lea", [str(audio_factory("lea.mp3"))], "fr", consent=True)
    (voice.folder / "meta.json").write_bytes(content)
    assert library.names() == ["Lea"] and library.unreadable() == [voice.folder]
    again = library.create("Saumon", voice.sample_paths, "fr", consent=True)  # depuis les anciens extraits
    assert again.folder != voice.folder
    library.delete("Saumon")
    assert all(Path(p).exists() for p in voice.sample_paths)  # jamais effacés sans le demander
    assert library.get("Lea").samples == other.samples


def test_voice_card_survives_a_power_cut(library, voice, monkeypatch):
    def cut(*args):
        raise OSError("coupure")

    with monkeypatch.context() as m:
        m.setattr("saumon_tts.paths.os.fsync", cut)
        with pytest.raises(OSError):
            library.set_engine("Saumon", "leger")
    assert library.get("Saumon").engine == "expressif"


def test_voice_from_a_newer_version_is_read(library, voice):
    meta = voice.folder / "meta.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(json.dumps({**data, "champ_futur": 1}), encoding="utf-8-sig")
    assert library.get("Saumon").samples == voice.samples


def test_card_written_while_chats_read_it(library, voice):
    """Sous Windows, remplacer un fichier en cours de lecture échoue : on réessaie."""
    import threading

    stop, missing = threading.Event(), []

    def read():
        while not stop.is_set():
            if library.get("Saumon") is None:
                missing.append(1)

    threads = [threading.Thread(target=read) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        for i in range(60):
            library.set_engine("Saumon", ("leger", "expressif")[i % 2])
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert not missing
