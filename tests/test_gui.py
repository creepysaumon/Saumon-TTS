"""Interface graphique (Qt sans écran) et scénarios complets de bout en bout."""

import functools
import json
import logging
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QDialog, QMessageBox  # noqa: E402

from saumon_tts import config as config_mod  # noqa: E402
from saumon_tts import engine as engine_mod  # noqa: E402
from saumon_tts import gui as gui_mod  # noqa: E402
from saumon_tts.engine import TTSEngine  # noqa: E402
from saumon_tts.voices import VoiceLibrary  # noqa: E402

from .test_twitch import FakeIrcServer  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def pump(qapp, cond, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return cond()


@pytest.fixture
def dialogs(monkeypatch):
    """Remplace les boîtes de dialogue modales : on enregistre leur texte."""
    shown = []

    def record(kind, answer=None):
        def f(parent, title, text, *a, **k):
            shown.append((kind, title, text))
            return answer
        return staticmethod(f)

    monkeypatch.setattr(QMessageBox, "warning", record("warning"))
    monkeypatch.setattr(QMessageBox, "information", record("information"))
    monkeypatch.setattr(QMessageBox, "question", record("question", QMessageBox.Yes))
    return shown


@pytest.fixture
def window_factory(qapp, tmp_path, monkeypatch, fake_model, fake_classic, dialogs):
    cfg_path = tmp_path / "config.json"
    monkeypatch.setattr(config_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(gui_mod, "VoiceLibrary", lambda: VoiceLibrary(tmp_path / "voices"))

    def fake_load(self, engines=("expressif",)):
        for e in engines:
            if e == "leger":
                self.load_light()
            elif e == "classique":
                self._classic = fake_classic
            else:
                self._model = fake_model
        self.device, self._device_ready = "cpu", True
        return "cpu"

    def fake_load_classic(self):
        self.model, self.host.device, self.host._device_ready = fake_classic, "cpu", True
        return fake_classic

    def fake_load_expressive(self):
        self.model, self.host.device, self.host._device_ready = fake_model, "cpu", True
        return fake_model

    monkeypatch.setattr(TTSEngine, "load", fake_load)
    monkeypatch.setattr(engine_mod.ClassicBackend, "load", fake_load_classic)
    monkeypatch.setattr(engine_mod.ExpressiveBackend, "load", fake_load_expressive)
    windows = []

    def make(license_accepted=True, **overrides):
        cfg = json.loads(json.dumps(config_mod.DEFAULT_CONFIG))
        cfg["model"]["license_accepted"] = license_accepted
        cfg["tts"]["user_cooldown_s"] = 0
        cfg["chat"]["auto_connect"] = False  # sauf pour les tests de la connexion au lancement
        for section, values in overrides.items():
            cfg[section].update(values)
        config_mod.save_config(cfg)
        w = gui_mod.MainWindow()
        windows.append(w)
        return w

    yield make
    for w in windows:
        w.close()
        for h in list(logging.getLogger().handlers):
            if isinstance(h, gui_mod.QtLogHandler):
                logging.getLogger().removeHandler(h)


def add_voice(w, audio_factory, name="Saumon", engine="expressif"):
    v = w.library.create(name, [str(audio_factory())], "fr", consent=True, engine=engine)
    w.config["tts"]["default_voice"] = w.config["tts"]["default_voice"] or name
    w._refresh_voices()
    return v


# --------------------------------------------------------------------------- interface
def test_window_builds(window_factory, qapp):
    w = window_factory()
    w.show()
    assert w.windowTitle().startswith("Saumon-TTS")
    tabs = w.centralWidget()
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Chat", "Voix", "Tester", "Paramètres", "Journal"]
    assert "!tts" in w.syntax_label.text()
    assert pump(qapp, lambda: "prêt" in w.model_label.text())


def test_icon_files_exist():
    from saumon_tts.paths import ASSETS_DIR

    for name in ("icon.png", "icon.ico", "icon.icns"):
        assert (ASSETS_DIR / name).stat().st_size > 1000


def test_output_devices_listed(window_factory):
    w = window_factory()
    items = [w.s_device.itemText(i) for i in range(w.s_device.count())]
    assert items[0] == "Périphérique par défaut du système"
    assert "Câble virtuel (FakeAPI)" in items and "Micro (FakeAPI)" not in items


def test_old_output_number_becomes_a_name(window_factory):
    w = window_factory(audio={"output_device": 2})
    assert w.s_device.currentText() == "Câble virtuel (FakeAPI)"
    saved = json.loads(config_mod.CONFIG_PATH.read_text(encoding="utf-8"))
    assert saved["audio"]["output_device"] == "Câble virtuel (FakeAPI)"


def test_unplugged_output_is_kept_then_found_again(window_factory, fake_sd):
    w = window_factory(audio={"output_device": "Casque (FakeAPI)"})
    assert w.s_device.currentText() == "Casque (FakeAPI) (introuvable)"
    assert w.s_device.currentData() == "Casque (FakeAPI)"
    fake_sd.plugged = ["Casque", "Haut-parleurs"]
    w.refresh_outputs()
    assert w.s_device.currentText() == "Casque (FakeAPI)"
    assert w.s_device.findText("Câble virtuel (FakeAPI)") < 0


def test_settings_saved(window_factory, audio_factory):
    w = window_factory()
    add_voice(w, audio_factory, "Saumon")
    add_voice(w, audio_factory, "Truite")
    w.s_command.setText("!parle")
    w.s_default_voice.setCurrentText("Truite")
    w.s_permission.setCurrentIndex(w.s_permission.findData("vip"))
    w.s_max_chars.setValue(120)
    w.s_ignored.setText("BotA, botb ,")
    w.s_banned.setText("zut, flûte")
    w.s_device.setCurrentIndex(w.s_device.findData("Câble virtuel (FakeAPI)"))
    w.s_volume.setValue(50)
    w.save_settings()
    saved = json.loads(config_mod.CONFIG_PATH.read_text(encoding="utf-8"))
    assert saved["tts"]["command"] == "!parle"
    assert saved["tts"]["default_voice"] == "Truite"
    assert saved["tts"]["permission"] == "vip"
    assert saved["tts"]["max_chars"] == 120
    assert saved["tts"]["ignored_users"] == ["bota", "botb"]
    assert saved["tts"]["banned_words"] == ["zut", "flûte"]
    assert saved["audio"]["output_device"] == "Câble virtuel (FakeAPI)"
    assert saved["audio"]["volume"] == 0.5
    assert "!parle" in w.syntax_label.text()


@pytest.mark.parametrize("bad", ["", "!t t"])
def test_invalid_command_refused(window_factory, dialogs, bad):
    w = window_factory()
    w.s_command.setText(bad)
    w.save_settings()
    assert dialogs and dialogs[-1][1] == "Commande"
    assert w.config["tts"]["command"] == "!tts"


def test_new_voice_dialog_validation(qapp, dialogs, audio_factory):
    dlg = gui_mod.NewVoiceDialog()
    dlg._accept()
    assert dialogs[-1][1] == "Nom manquant"
    dlg.name.setText("Saumon")
    dlg._accept()
    assert dialogs[-1][1] == "Audio manquant"
    dlg.files.append(str(audio_factory()))
    dlg._accept()
    assert dialogs[-1][1] == "Accord requis"
    dlg.consent.setChecked(True)
    dlg._accept()
    assert dlg.result() == QDialog.Accepted


def test_create_voice_from_mp3(window_factory, qapp, audio_factory, monkeypatch, fake_light):
    mp3 = str(audio_factory("macron.mp3"))

    def fake_exec(dlg):
        dlg.name.setText("Ma Voix")
        dlg.files.append(mp3)
        dlg.consent.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(gui_mod.NewVoiceDialog, "exec", fake_exec)
    w = window_factory()
    w.new_voice()
    assert pump(qapp, lambda: w.voice_table.rowCount() == 1)
    assert "Ma Voix" in w.voice_table.item(0, 0).text()
    assert "★" in w.voice_table.item(0, 0).text()  # première voix = voix par défaut
    assert w.config["tts"]["default_voice"] == "Ma Voix"
    assert w.library.get("Ma Voix").engine == "leger"  # moteur par défaut
    assert w.engine.is_loaded("leger") and len(w.engine.backends["leger"].refs)
    assert w.voice_table.cellWidget(0, 2).currentText() == "Léger"
    w.close()
    assert fake_light.closed
    assert w.test_voice.currentText() == "Ma Voix"


def test_create_voice_with_classic_engine(window_factory, qapp, audio_factory, monkeypatch, fake_classic):
    mp3 = str(audio_factory("gadget.mp3"))

    def fake_exec(dlg):
        dlg.name.setText("Gadget")
        dlg.files.append(mp3)
        dlg.consent.setChecked(True)
        dlg.engine.setCurrentIndex(dlg.engine.findData("classique"))
        return QDialog.Accepted

    monkeypatch.setattr(gui_mod.NewVoiceDialog, "exec", fake_exec)
    w = window_factory()
    w.new_voice()
    assert pump(qapp, lambda: w.voice_table.rowCount() == 1 and fake_classic.latent_calls)
    assert w.library.get("Gadget").engine == "classique"


def choose_engine(w, row, engine):
    """Comme un clic dans la liste déroulante de la colonne Moteur."""
    combo = w.voice_table.cellWidget(row, 2)
    combo.setCurrentIndex(combo.findData(engine))
    combo.activated.emit(combo.currentIndex())


def test_engine_column(window_factory, qapp, audio_factory, fake_model, fake_classic):
    w = window_factory()
    add_voice(w, audio_factory, "Ana", engine="classique")
    add_voice(w, audio_factory, "Gadget", engine="expressif")
    engines = lambda: [w.voice_table.cellWidget(r, 2).currentData() for r in range(2)]  # noqa: E731
    assert engines() == ["classique", "expressif"]
    prepared = []
    w.bridge.engine_changed.connect(lambda *a: prepared.append(a))
    choose_engine(w, 1, "classique")  # sans sélectionner la ligne
    assert w.library.get("Gadget").engine == "classique" and w.library.get("Ana").engine == "classique"
    assert pump(qapp, lambda: fake_classic.latent_calls)
    choose_engine(w, 0, "expressif")
    assert w.library.get("Ana").engine == "expressif" and engines() == ["expressif", "classique"]
    assert pump(qapp, lambda: fake_model.analyze_calls)
    # Supprimée pendant sa préparation, « Ana » donnerait une erreur affichée dans le test suivant.
    assert pump(qapp, lambda: len(prepared) == 2) and not any(error for _message, error in prepared)
    w.remove_voice("Ana")  # les lignes remontent : chaque liste suit sa voix
    assert w.voice_table.cellWidget(0, 2).voice == "Gadget"
    assert w.voice_table.cellWidget(0, 2).currentData() == "classique"


def test_no_licence_question_to_test_an_expressive_voice(window_factory, audio_factory, monkeypatch):
    w = window_factory(license_accepted=False)
    add_voice(w, audio_factory, "Gadget", engine="expressif")
    asked = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: asked.append(1) or QMessageBox.No)
    w.test_voice.setCurrentText("Gadget")
    w.test_text.setPlainText("salut")
    w.test_speak()
    assert asked == []


def test_classic_licence_asked_once(window_factory, audio_factory, monkeypatch):
    w = window_factory(license_accepted=False)
    asked = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: asked.append(1) or QMessageBox.Yes)
    assert w.ensure_license("expressif") is True and asked == []
    assert w.ensure_license("classique") is True and asked == [1]
    assert w.ensure_license("classique") is True and asked == [1]
    assert json.loads(config_mod.CONFIG_PATH.read_text())["model"]["license_accepted"] is True


def test_classic_licence_refused_keeps_expressive(window_factory, audio_factory, monkeypatch):
    w = window_factory(license_accepted=False)
    add_voice(w, audio_factory, "Gadget", engine="expressif")
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.No)
    choose_engine(w, 0, "classique")
    assert w.library.get("Gadget").engine == "expressif"
    assert w.voice_table.cellWidget(0, 2).currentData() == "expressif"  # la liste revient en arrière


def test_voice_created_offline_is_announced_as_created(window_factory, qapp, audio_factory, monkeypatch, dialogs):
    """Moteur impossible à télécharger : la voix existe, il ne faut pas dire le contraire."""
    import socket
    import urllib.error

    from saumon_tts import download

    def offline(url, *a, **k):
        raise urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))

    def fake_exec(dlg):
        dlg.name.setText("Saumon")
        dlg.files.append(str(audio_factory()))
        dlg.clean.setChecked(False)
        dlg.consent.setChecked(True)
        return QDialog.Accepted

    def load(self, engines=()):
        download.fetch("https://exemple.invalid/m.bin", config_mod.CONFIG_PATH.parent / "m.bin", "0" * 64)

    monkeypatch.setattr(download.urllib.request, "urlopen", offline)
    monkeypatch.setattr(gui_mod.NewVoiceDialog, "exec", fake_exec)
    w = window_factory()
    monkeypatch.setattr(TTSEngine, "load", load)
    monkeypatch.setattr(TTSEngine, "is_loaded", lambda self, engine: False)
    w.new_voice()
    assert pump(qapp, lambda: dialogs)
    kind, title, text = dialogs[-1]
    assert kind == "information" and title == "Voix « Saumon » créée"
    assert "pas de connexion internet" in text and "getaddrinfo" not in text and "enregistrée" in text
    assert w.library.names() == ["Saumon"] and w.config["tts"]["default_voice"] == "Saumon"
    assert "pas de connexion internet" in w.model_label.text()


def test_engine_changed_offline_is_explained(window_factory, qapp, audio_factory, monkeypatch, dialogs):
    w = window_factory()
    add_voice(w, audio_factory, "Saumon")

    def broken(self, engines=()):
        raise OSError("[Errno 11001] getaddrinfo failed")

    monkeypatch.setattr(TTSEngine, "load", broken)
    monkeypatch.setattr(TTSEngine, "is_loaded", lambda self, engine: False)
    w.set_voice_engine("Saumon", "expressif")
    assert pump(qapp, lambda: any("pas encore prêt" in d[2] for d in dialogs))
    assert not any(d[1] == "Extrait non ajouté" for d in dialogs)
    assert w.library.get("Saumon").engine == "expressif"


def test_create_voice_error_shown(window_factory, qapp, tmp_path, monkeypatch, dialogs):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"nope")

    def fake_exec(dlg):
        dlg.name.setText("Cassée")
        dlg.files.append(str(bad))
        dlg.consent.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(gui_mod.NewVoiceDialog, "exec", fake_exec)
    w = window_factory()
    w.new_voice()
    assert pump(qapp, lambda: any(d[1] == "Voix non créée" for d in dialogs))
    assert w.voice_table.rowCount() == 0


def test_delete_and_default_voice(window_factory, audio_factory):
    w = window_factory()
    add_voice(w, audio_factory, "Saumon")
    add_voice(w, audio_factory, "Truite")
    w.voice_table.selectRow(1)
    w.set_default_voice()
    assert w.config["tts"]["default_voice"] == "Truite"
    w.voice_table.selectRow(1)
    w.delete_voice()
    assert w.library.names() == ["Saumon"]
    assert w.config["tts"]["default_voice"] == ""


def test_test_tab_starts_on_the_default_voice(window_factory, audio_factory):
    first = window_factory()
    for name in ("Anguille", "Saumon", "Truite"):
        add_voice(first, audio_factory, name)
    w = window_factory(tts={"default_voice": "Saumon"})  # redémarrage : les voix sont déjà là
    assert w.test_voice.currentText() == "Saumon"
    # ensuite, le choix fait dans l'onglet Tester n'est pas écrasé
    w.test_voice.setCurrentText("Truite")
    w.save_settings()
    assert w.test_voice.currentText() == "Truite" and w.config["tts"]["default_voice"] == "Saumon"
    # la voix choisie est supprimée : retour à la voix par défaut
    assert w.remove_voice("Truite") is True
    assert w.test_voice.currentText() == "Saumon"


@pytest.mark.parametrize("default", ["", "Disparue"])
def test_test_tab_without_usable_default_voice(window_factory, audio_factory, default):
    first = window_factory()
    for name in ("Anguille", "Saumon"):
        add_voice(first, audio_factory, name)
    w = window_factory(tts={"default_voice": default})
    assert w.test_voice.currentText() == "Anguille"


def test_delete_voice_then_recreate_same_name(window_factory, audio_factory, fake_model):
    """Supprimer une voix ne laisse rien : ni fichiers, ni cache du modèle, ni réglage."""
    w = window_factory()
    v = add_voice(w, audio_factory, "Saumon")
    w.engine.load()
    w.engine.prepare_voice(v)
    w.config["tts"]["default_voice"] = "saumon"
    assert len(w.engine.backends["expressif"].conds)
    assert w.remove_voice("Saumon") is True
    assert len(w.engine.backends["expressif"].conds) == 0 and w.config["tts"]["default_voice"] == ""
    assert list(w.library.root.iterdir()) == []
    assert json.loads(config_mod.CONFIG_PATH.read_text())["tts"]["default_voice"] == ""
    assert w.voice_table.rowCount() == 0 and w.test_voice.count() == 0
    v2 = add_voice(w, audio_factory, "Saumon")
    assert v2.folder == v.folder and w.library.names() == ["Saumon"]


def test_delete_voice_failure_is_reported(window_factory, audio_factory, dialogs, monkeypatch):
    import saumon_tts.voices as voices_mod

    w = window_factory()
    add_voice(w, audio_factory, "Saumon")
    monkeypatch.setattr(voices_mod, "remove_tree", lambda path: False)
    assert w.remove_voice("Saumon") is False
    assert dialogs[-1][1] == "Supprimer" and "Saumon" in dialogs[-1][2]


def test_test_tab_plays(window_factory, qapp, audio_factory, fake_sd):
    w = window_factory()
    add_voice(w, audio_factory)
    w.test_voice.setCurrentText("Saumon")
    w.test_text.setPlainText("Ceci est un test")
    w.test_speak()
    assert fake_sd.wait_played(1)
    assert pump(qapp, lambda: "Test (Saumon) : Ceci est un test" in w.events_view.toPlainText())


def test_test_tab_without_voice(window_factory, dialogs):
    w = window_factory()
    w.test_speak()
    assert dialogs[-1][1] == "Aucune voix"


@pytest.fixture
def save_as(monkeypatch):
    """Remplace la fenêtre « Enregistrer sous » : répond `answer`, garde le chemin proposé."""
    class Dialog:
        answer, proposed = "", []

    def ask(parent, title, path, filters):
        Dialog.proposed.append(Path(path))
        return str(Dialog.answer), filters

    Dialog.proposed = []
    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName", staticmethod(ask))
    return Dialog


def test_export_mp3(window_factory, qapp, audio_factory, fake_sd, fake_model, save_as, tmp_path):
    import soundfile as sf

    w = window_factory(audio={"volume": 0.1})  # le volume d'écoute ne change pas le fichier
    add_voice(w, audio_factory)
    w.test_text.setPlainText("(angry) Tu as perdu.")
    save_as.answer = tmp_path / "Été 日本.mp3"
    w.export_btn.click()
    assert not w.export_btn.isEnabled()
    assert pump(qapp, w.export_btn.isEnabled)
    assert save_as.proposed[0].name == "Saumon.mp3"
    assert "MP3 enregistré" in w.statusBar().currentMessage() and "Exporter" in w.export_btn.text()
    assert sf.info(str(save_as.answer)).format == "MP3"
    audio, sr = sf.read(str(save_as.answer))
    assert sr == 48000 and audio.ndim == 1 and len(audio) >= 48000 * 0.1 and abs(audio).max() > 0.4
    assert fake_model.generate_calls[-1]["text"] == "Tu as perdu!"  # mêmes émotions qu'à la lecture
    assert fake_sd.played == []
    w.export_btn.click()  # le dossier est retenu
    assert save_as.proposed[1].parent == tmp_path
    assert pump(qapp, w.export_btn.isEnabled)


def test_export_mp3_cancelled_or_nothing_to_say(window_factory, audio_factory, fake_model, save_as, dialogs):
    w = window_factory()
    w.export_mp3()
    assert dialogs[-1][1] == "Aucune voix" and save_as.proposed == []
    add_voice(w, audio_factory)
    w.export_mp3()  # fenêtre fermée sans choisir
    assert len(save_as.proposed) == 1 and w.export_btn.isEnabled() and fake_model.generate_calls == []
    w.test_text.setPlainText("  ")
    w.export_mp3()
    assert len(save_as.proposed) == 1


def test_export_mp3_adds_extension_without_silent_overwrite(
        window_factory, qapp, audio_factory, save_as, tmp_path, monkeypatch):
    w = window_factory()
    add_voice(w, audio_factory)
    save_as.answer = tmp_path / "clip v1.2"
    existing = tmp_path / "clip v1.2.mp3"
    existing.write_bytes(b"ancien")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    w.export_mp3()
    assert w.export_btn.isEnabled() and existing.read_bytes() == b"ancien"
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    w.export_mp3()
    assert pump(qapp, w.export_btn.isEnabled)
    assert existing.read_bytes() != b"ancien"


def test_export_mp3_errors_are_shown(window_factory, qapp, audio_factory, fake_model, save_as, tmp_path, dialogs):
    w = window_factory()
    add_voice(w, audio_factory)
    fake_model.fail_on = "plante"
    w.test_text.setPlainText("ça plante")
    save_as.answer = tmp_path / "a.mp3"
    save_as.answer.write_bytes(b"ancien")
    w.export_mp3()
    assert pump(qapp, w.export_btn.isEnabled)
    assert dialogs[-1][0] == "warning" and "échec simulé" in dialogs[-1][2]
    assert save_as.answer.read_bytes() == b"ancien"
    w.test_text.setPlainText("bonjour")
    save_as.answer = tmp_path / "absent" / "a.mp3"
    w.export_mp3()
    assert pump(qapp, w.export_btn.isEnabled)
    assert "introuvable" in dialogs[-1][2]


def test_synthesis_error_in_status_bar(window_factory, qapp, audio_factory, fake_model):
    w = window_factory()
    add_voice(w, audio_factory)
    fake_model.fail_on = "plante"
    w._simulate_chat("!tts ça plante")
    assert pump(qapp, lambda: "Synthèse impossible" in w.statusBar().currentMessage())


def test_simulated_chat(window_factory, qapp, audio_factory, fake_sd):
    w = window_factory()
    add_voice(w, audio_factory, "Saumon")
    add_voice(w, audio_factory, "Truite")
    w._simulate_chat("!tts truite: bonjour")
    assert fake_sd.wait_played(1)
    assert pump(qapp, lambda: "(Truite) : bonjour" in w.events_view.toPlainText())


def test_tts_disabled(window_factory, qapp, audio_factory, fake_sd):
    w = window_factory()
    add_voice(w, audio_factory)
    w.enabled_box.setChecked(False)
    w._simulate_chat("!tts bonjour")
    time.sleep(0.3)
    assert fake_sd.played == []


def test_ignored_reason_logged(window_factory, qapp):
    w = window_factory()
    w._simulate_chat("!tts bonjour")
    assert pump(qapp, lambda: "aucune voix" in w.events_view.toPlainText())


def test_pause_button(window_factory, qapp, audio_factory, fake_sd):
    w = window_factory()
    add_voice(w, audio_factory)
    w.pause_btn.setChecked(True)
    assert "Reprendre" in w.pause_btn.text()
    w._simulate_chat("!tts en pause")
    time.sleep(0.4)
    assert fake_sd.played == []
    w.pause_btn.setChecked(False)
    assert fake_sd.wait_played(1)


def test_no_license_for_expressive_engine(window_factory, monkeypatch):
    """Le moteur expressif est sous licence libre : aucune fenêtre de licence."""
    w = window_factory(license_accepted=False)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: pytest.fail("fenêtre de licence"))
    assert w.ensure_license("expressif") is True


def test_connect_requires_channel(window_factory, dialogs):
    w = window_factory()
    w.channel_edit.setText("")
    w.toggle_chat()
    assert dialogs[-1][1] == "Chaîne"
    assert w.chat is None


# --------------------------------------------------------------------------- bout en bout
@pytest.fixture
def irc(monkeypatch):
    server = FakeIrcServer()
    monkeypatch.setattr(
        gui_mod, "TwitchChatClient",
        functools.partial(gui_mod.TwitchChatClient, host="127.0.0.1", port=server.port, use_tls=False),
    )
    yield server
    server.close()


def test_end_to_end_twitch_chat(window_factory, qapp, audio_factory, irc, fake_sd, fake_model):
    """Chat Twitch (faux serveur) -> commande -> synthèse (modèle simulé) -> carte son."""
    w = window_factory()
    add_voice(w, audio_factory, "Saumon")
    add_voice(w, audio_factory, "Truite")
    w.channel_edit.setText("#MaChaine")
    w.toggle_chat()
    assert irc.expect("JOIN") == "JOIN #machaine"
    assert pump(qapp, lambda: w.chat_status_labels["twitch"].text() == "Connecté à #machaine")
    assert w.connect_btn.text() == "Tout déconnecter"
    assert json.loads(config_mod.CONFIG_PATH.read_text())["twitch"]["channel"] == "machaine"

    irc.send(":a!a@a.tmi.twitch.tv PRIVMSG #machaine :message normal sans commande")
    irc.send("@badges=;display-name=Alice :alice!alice@alice.tmi.twitch.tv PRIVMSG #machaine :!tts truite: Salut le stream")
    irc.send("@badges= :nightbot!n@n.tmi.twitch.tv PRIVMSG #machaine :!tts pub")
    irc.send("@badges= :bob!bob@bob.tmi.twitch.tv PRIVMSG #machaine :!tts Coucou")
    assert fake_sd.wait_played(2)
    time.sleep(0.3)
    assert [c["text"] for c in fake_model.generate_calls] == ["Salut le stream", "Coucou"]
    assert len(fake_sd.played) == 2
    assert pump(qapp, lambda: "Alice (Truite) : Salut le stream" in w.events_view.toPlainText())
    assert "nightbot est ignoré" in w.events_view.toPlainText()

    # un modo coupe la lecture en cours
    fake_sd.play_seconds = 30
    irc.send("@badges= :carl!c@c PRIVMSG #machaine :!tts un très long message")
    assert fake_sd.wait_played(3)
    irc.send("@badges=moderator/1;mod=1 :modo!m@m PRIVMSG #machaine :!ttsskip")
    assert pump(qapp, lambda: fake_sd.stops == 1)

    w.toggle_chat()
    assert w.chat is None and w.connect_btn.text() == "Tout connecter"


def test_auto_connect_on_start(window_factory, qapp, irc, audio_factory):
    w = window_factory(twitch={"channel": "machaine"}, chat={"auto_connect": True})
    assert irc.expect("JOIN") == "JOIN #machaine"


def test_auto_connect_only_filled_platforms_and_survives_failure(window_factory, qapp, dialogs, monkeypatch):
    class Broken(FakeChatClient):
        def start(self):
            raise OSError("pas de réseau")

    FakeChatClient.instances = []
    for cls in ("TwitchChatClient", "YouTubeChatClient", "TikTokChatClient"):
        monkeypatch.setattr(gui_mod, cls, FakeChatClient)
    monkeypatch.setattr(gui_mod, "KickChatClient", Broken)
    w = window_factory(twitch={"channel": "a"}, kick={"channel": "b"}, youtube={"channel": " "},
                       tiktok={"channel": "@c"}, chat={"auto_connect": True})
    assert set(w.chats) == {"twitch", "tiktok"}  # Kick en panne, YouTube vide
    assert "pas de réseau" in w.chat_status_labels["kick"].text()
    assert w.chat_buttons["kick"].isEnabled()    # on peut réessayer à la main
    assert not dialogs                           # aucune fenêtre au lancement, même sans voix


def test_no_auto_connect_when_unchecked(window_factory):
    w = window_factory(twitch={"channel": "machaine"}, chat={"auto_connect": False})
    assert w.chats == {} and not w.auto_connect.isChecked()


def test_new_voice_dialog_add_paths_and_drop(qapp):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    dlg = gui_mod.NewVoiceDialog()
    assert dlg.acceptDrops()
    dlg.add_paths(["/a/voix.mp3", "/a/voix.mp3", "", "/a/clip.mp4"])
    assert dlg.files == ["/a/voix.mp3", "/a/clip.mp4"]
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile("/b/extrait.opus"), QUrl("https://exemple.com/x.mp3")])
    event = QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    dlg.dropEvent(event)
    assert dlg.files[-1].endswith("extrait.opus") and len(dlg.files) == 3
    assert dlg.file_list.count() == 3


def test_compute_choices_cover_all_gpus(window_factory):
    w = window_factory()
    keys = [w.s_compute.itemData(i) for i in range(w.s_compute.count())]
    assert keys == ["auto", "cuda", "xpu", "mps", "cpu"]


@pytest.mark.parametrize("device", ["xpu", "mps"])
def test_compute_choice_saved(window_factory, device):
    w = window_factory()
    w.s_compute.setCurrentIndex(w.s_compute.findData(device))
    w.save_settings()
    assert json.loads(config_mod.CONFIG_PATH.read_text(encoding="utf-8"))["model"]["device"] == device


def test_download_progress_shown_then_removed(window_factory, qapp):
    from saumon_tts import download

    w = window_factory()
    assert pump(qapp, lambda: not w._model_loading)
    qapp.processEvents()
    w.bridge.model_status.emit("Modèle : chargement...")
    qapp.processEvents()
    download.on_progress(42, 4_580_080_592)
    qapp.processEvents()
    assert w.model_label.text() == "Modèle : téléchargement, 42 % de 4.6 Go"
    download.on_progress(None, 0)
    qapp.processEvents()
    assert w.model_label.text() == "Modèle : chargement..."


def test_loading_message_does_not_mention_a_download(window_factory, audio_factory, monkeypatch):
    """Modèles déjà sur le disque : annoncer un téléchargement faisait croire qu'ils revenaient à chaque fois."""
    w = window_factory()
    add_voice(w, audio_factory, "Saumon")
    said = []
    w.bridge.model_status.connect(said.append)
    monkeypatch.setattr(w.voices, "engines_to_load", lambda: ("expressif",))
    monkeypatch.setattr(w.voices, "begin_loading", lambda: True)
    monkeypatch.setattr(w.voices, "load_engines", lambda engines: None)
    w.load_model_async()
    assert said[0] == "Modèle : chargement..."


def test_gpu_fallback_shown_in_status(window_factory, qapp):
    w = window_factory()
    statuses = []
    w.bridge.model_status.connect(statuses.append)
    w.engine.on_device_change("Processeur (lent)")
    qapp.processEvents()
    assert statuses and "Processeur (lent)" in statuses[-1]


# --------------------------------------------------------------------------- mise à jour
@pytest.fixture
def no_git(monkeypatch):
    monkeypatch.setattr(gui_mod.updater, "is_dev_checkout", lambda *a: False)


def test_update_settings_show_version(window_factory):
    from saumon_tts import __version__

    w = window_factory()
    assert __version__ in w.version_label.text()
    assert w.s_check_updates.isChecked()
    w.s_check_updates.setChecked(False)
    w.save_settings()
    saved = json.loads(config_mod.CONFIG_PATH.read_text(encoding="utf-8"))
    assert saved["updates"]["check_on_start"] is False


def test_manual_check_already_latest(window_factory, qapp, dialogs, monkeypatch, no_git):
    monkeypatch.setattr(gui_mod.updater, "check_for_update", lambda: None)
    w = window_factory()
    w.check_update_async(manual=True)
    assert pump(qapp, lambda: any("dernière version" in d[2] for d in dialogs))
    assert not w.update_btn.isVisible()


def test_manual_check_in_git_clone(window_factory, dialogs, monkeypatch):
    monkeypatch.setattr(gui_mod.updater, "is_dev_checkout", lambda *a: True)
    monkeypatch.setattr(gui_mod.updater, "check_for_update", lambda: pytest.fail("pas de requête"))
    w = window_factory()
    w.check_update_async(manual=True)
    assert any("git pull" in d[2] for d in dialogs)


def test_check_error_is_silent_at_startup(window_factory, qapp, dialogs, monkeypatch, no_git):
    def boom():
        raise gui_mod.updater.UpdateError("hors ligne")

    monkeypatch.setattr(gui_mod.updater, "check_for_update", boom)
    w = window_factory()
    w.check_update_async(manual=False)
    assert pump(qapp, lambda: not w._update_busy)
    assert not dialogs
    w.check_update_async(manual=True)
    assert pump(qapp, lambda: any("hors ligne" in d[2] for d in dialogs))


def test_startup_check_respects_setting(window_factory, monkeypatch, no_git):
    calls = []
    monkeypatch.delenv("SAUMON_TTS_NO_UPDATE_CHECK")
    monkeypatch.setattr(gui_mod.MainWindow, "check_update_async", lambda self, manual=False: calls.append(manual))
    window_factory(updates={"check_on_start": False})
    assert calls == []
    window_factory()
    assert calls == [False]


def test_update_found_then_installed(window_factory, qapp, dialogs, monkeypatch, no_git):
    info = gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "https://exemple/page", "a.zip", "u", None)
    monkeypatch.setattr(gui_mod.updater, "check_for_update", lambda: info)
    applied = []

    def fake_apply(i, progress=None):
        progress(50, 100)
        applied.append(i)
        return gui_mod.updater.UpdateResult("0.1.1", "9.0.0", False)

    monkeypatch.setattr(gui_mod.updater, "download_and_apply", fake_apply)
    restarted = []
    monkeypatch.setattr(gui_mod.MainWindow, "_run_after_exit", lambda self, what: restarted.append(what))
    monkeypatch.setattr(gui_mod.MainWindow, "_ask_update", lambda self, i: gui_mod.update_dialog.LATER)
    w = window_factory()
    w.show()
    w.check_update_async(manual=False)
    assert pump(qapp, lambda: w.update_btn.isVisible())
    assert "9.0.0" in w.update_btn.text() and "9.0.0" in w.version_label.text()

    w.start_update(info)
    assert pump(qapp, lambda: restarted)
    assert applied == [info] and restarted == ["restart"]
    assert not w.update_btn.isVisible()
    assert any("Redémarrer" in d[2] for d in dialogs)


def _startup_check(w, qapp):
    w.check_update_async(manual=False)
    assert pump(qapp, lambda: not w._update_busy)


def test_popup_at_launch_when_new_version(window_factory, qapp, monkeypatch, no_git):
    """Comme OBS : au lancement, une fenêtre annonce la nouvelle version."""
    info = gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "p", "a.zip", "u", None, notes="- mieux")
    monkeypatch.setattr(gui_mod.updater, "check_for_update", lambda: info)
    asked, started = [], []
    monkeypatch.setattr(gui_mod.MainWindow, "_ask_update", lambda self, i: asked.append(i) or gui_mod.update_dialog.UPDATE)
    monkeypatch.setattr(gui_mod.MainWindow, "start_update", lambda self, i: started.append(i))
    w = window_factory()
    _startup_check(w, qapp)
    assert asked == [info] and started == [info]


def test_popup_later_asks_again_next_launch(window_factory, qapp, monkeypatch, no_git):
    info = gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "p", "a.zip", "u", None)
    monkeypatch.setattr(gui_mod.updater, "check_for_update", lambda: info)
    asked = []
    monkeypatch.setattr(gui_mod.MainWindow, "_ask_update", lambda self, i: asked.append(i) or gui_mod.update_dialog.LATER)
    monkeypatch.setattr(gui_mod.MainWindow, "start_update", lambda self, i: pytest.fail("pas de mise à jour"))
    w = window_factory()
    _startup_check(w, qapp)
    assert w.update_btn.isVisibleTo(w)  # le bouton discret reste là
    _startup_check(window_factory(), qapp)
    assert len(asked) == 2
    assert json.loads(config_mod.CONFIG_PATH.read_text(encoding="utf-8"))["updates"]["skipped_version"] == ""


def test_skipped_version_no_popup_until_next_one(window_factory, qapp, monkeypatch, no_git):
    infos = [gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "p", "a.zip", "u", None)]
    monkeypatch.setattr(gui_mod.updater, "check_for_update", lambda: infos[0])
    asked = []
    monkeypatch.setattr(gui_mod.MainWindow, "_ask_update", lambda self, i: asked.append(i.version) or gui_mod.update_dialog.SKIP)
    w = window_factory()
    _startup_check(w, qapp)
    assert asked == ["9.0.0"]
    saved = json.loads(config_mod.CONFIG_PATH.read_text(encoding="utf-8"))
    assert saved["updates"]["skipped_version"] == "9.0.0"

    w = window_factory(updates={"skipped_version": "9.0.0"})
    _startup_check(w, qapp)
    assert asked == ["9.0.0"]  # pas de fenêtre au lancement...
    assert w.update_btn.isVisibleTo(w) and "9.0.0" in w.update_btn.text()  # ...mais le bouton discret reste
    w.check_update_async(manual=True)  # une recherche demandée l'affiche quand même
    assert pump(qapp, lambda: len(asked) == 2)

    infos[0] = gui_mod.updater.ReleaseInfo("9.1.0", "v9.1.0", "p", "a.zip", "u", None)
    _startup_check(window_factory(updates={"skipped_version": "9.0.0"}), qapp)
    assert asked[-1] == "9.1.0"  # la version suivante est annoncée


def test_popup_waits_for_other_question(window_factory, qapp, monkeypatch, no_git):
    info = gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "p", "a.zip", "u", None)
    asked = []
    monkeypatch.setattr(gui_mod.MainWindow, "_ask_update", lambda self, i: asked.append(i) or gui_mod.update_dialog.LATER)
    w = window_factory()
    w._update_info = info
    other = QDialog(w)
    other.setModal(True)
    other.show()
    w._offer_update()
    assert not asked
    other.close()
    assert pump(qapp, lambda: asked == [info])


def test_update_dialog_shows_notes_and_choices(qapp):
    from saumon_tts.update_dialog import LATER, SKIP, UPDATE, UpdateDialog, should_pop_up

    info = gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "https://exemple/page", "a.zip", "u", None,
                                       notes="## Nouveautés\n- **voix** plus belles")
    d = UpdateDialog(info, current="0.4.1")
    assert "voix plus belles" in d.notes.toPlainText() and "##" not in d.notes.toPlainText()
    assert d.update_btn.isDefault() and d.choice == LATER
    for btn, choice in ((d.skip_btn, SKIP), (d.later_btn, LATER), (d.update_btn, UPDATE)):
        btn.click()
        assert d.choice == choice
    empty = UpdateDialog(gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "https://exemple/page", "a", "u", None))
    assert "https://exemple/page" in empty.notes.toHtml()
    assert should_pop_up("9.0.0", "") and should_pop_up("9.1.0", "9.0.0")
    assert not should_pop_up("9.0.0", "9.0.0") and not should_pop_up("9.0.0", "v9.0.0")


def test_update_needing_install(window_factory, qapp, dialogs, monkeypatch):
    info = gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "p", "a.zip", "u", None)
    monkeypatch.setattr(gui_mod.updater, "download_and_apply",
                        lambda i, progress=None: gui_mod.updater.UpdateResult("0.1.1", "9.0.0", True))
    ran = []
    monkeypatch.setattr(gui_mod.MainWindow, "_run_after_exit", lambda self, what: ran.append(what))
    w = window_factory()
    w.start_update(info)
    assert pump(qapp, lambda: any("dépendances" in d[2] for d in dialogs))
    if gui_mod.sys.platform == "win32":
        assert ran == ["install"]
    else:
        assert ran == [] and any("install.sh" in d[2] for d in dialogs)


def test_update_failure_reported(window_factory, qapp, dialogs, monkeypatch):
    def boom(i, progress=None):
        raise gui_mod.updater.UpdateError("Le fichier téléchargé est corrompu.")

    monkeypatch.setattr(gui_mod.updater, "download_and_apply", boom)
    w = window_factory()
    w.start_update(gui_mod.updater.ReleaseInfo("9.0.0", "v9.0.0", "p", "a.zip", "u", None))
    assert pump(qapp, lambda: any("corrompu" in d[2] for d in dialogs))
    assert w.check_update_btn.isEnabled()


# --------------------------------------------------------------------------- variations
def test_syntax_help_lists_styles(window_factory):
    w = window_factory()
    text = w.syntax_label.text()
    assert "(angry)" in text and "(asmr)" in text and "(echo)" in text


def test_test_tab_with_style(window_factory, qapp, audio_factory, fake_sd, fake_model):
    w = window_factory()
    add_voice(w, audio_factory)
    w.test_voice.setCurrentText("Saumon")
    w.test_text.setPlainText("(angry) Tu as perdu.")
    w.test_speak()
    assert fake_sd.wait_played(1)
    assert fake_model.generate_calls[-1]["text"] == "Tu as perdu!"
    assert pump(qapp, lambda: "Test (Saumon, énervée)" in w.events_view.toPlainText())


def test_styles_setting_saved(window_factory):
    w = window_factory()
    w.s_allow_styles.setChecked(False)
    w.save_settings()
    assert w.config["tts"]["allow_styles"] is False
    assert "(angry)" not in w.syntax_label.text()


def test_emotion_samples_added_and_removed(window_factory, qapp, audio_factory):
    w = window_factory()
    add_voice(w, audio_factory)
    w.save_style_samples("Saumon", "fear", [str(audio_factory("peur.wav", seconds=4))])
    assert pump(qapp, lambda: w.voice_table.item(0, 4).text() == "(fear)")
    w.save_style_samples("Saumon", "fear", [])
    assert pump(qapp, lambda: w.voice_table.item(0, 4).text() == "—")


def test_emotion_dialog_lists_emotions_only(window_factory, qapp, audio_factory):
    from saumon_tts.gui import EmotionSamplesDialog

    w = window_factory()
    v = add_voice(w, audio_factory)
    dlg = EmotionSamplesDialog(w, v)
    keys = [dlg.style_combo.itemData(i) for i in range(dlg.style_combo.count())]
    assert keys == ["angry", "fear", "asmr", "happy", "sad", "surprised", "cry", "shout"]


def test_emotions_button_needs_selection(window_factory, dialogs):
    w = window_factory()
    w.edit_emotions()
    assert dialogs[-1][1] == "Émotions"


# --------------------------------------------------------------------------- langues
@pytest.mark.parametrize("code", ["fr", "en", "zh", "hi", "es", "ar", "bn", "pt", "id", "ur"])
def test_window_in_every_language(window_factory, qapp, code):
    from saumon_tts import i18n

    try:
        i18n.set_language(code)
        w = window_factory()
        w.show()
        tabs = w.centralWidget()
        names = [tabs.tabText(i) for i in range(tabs.count())]
        assert names[1] == i18n.tr("Voix")
        if code != "fr":
            assert names[1] != "Voix" and names[3] != "Paramètres"
        assert "!tts" in w.syntax_label.text()
        dlg = gui_mod.NewVoiceDialog(w)
        assert dlg.language.currentData() == i18n.SPEECH_LANGUAGE_FOR_UI[code]
    finally:
        i18n.set_language("fr")


@pytest.mark.parametrize("code, rtl", [("ar", True), ("ur", True), ("hi", False), ("fr", False)])
def test_setup_language_direction(qapp, monkeypatch, code, rtl):
    from PySide6.QtCore import Qt

    from saumon_tts import i18n

    monkeypatch.delenv("SAUMON_TTS_LANG", raising=False)
    try:
        assert gui_mod.setup_language(qapp, {"ui": {"language": code}}) == code
        assert qapp.layoutDirection() == (Qt.RightToLeft if rtl else Qt.LeftToRight)
    finally:
        i18n.set_language("fr")
        qapp.setLayoutDirection(Qt.LeftToRight)


def test_language_setting_saved_and_restart_offered(window_factory, dialogs, monkeypatch):
    monkeypatch.delenv("SAUMON_TTS_LANG", raising=False)
    w = window_factory()
    restarts = []
    monkeypatch.setattr(w, "_run_after_exit", restarts.append)
    w.s_language.setCurrentIndex(w.s_language.findData("ur"))
    w.save_settings()
    assert json.loads(config_mod.CONFIG_PATH.read_text(encoding="utf-8"))["ui"]["language"] == "ur"
    assert w.config["ui"]["language"] == "ur"
    # Proposé dans la langue choisie (ici l'ourdou), puis redémarrage.
    assert any(kind == "question" and "Saumon-TTS" in text and "Redémarrer" not in text
               for kind, _, text in dialogs)
    assert restarts == ["restart"]


def test_same_language_no_restart(window_factory, dialogs, monkeypatch):
    monkeypatch.delenv("SAUMON_TTS_LANG", raising=False)
    w = window_factory()
    monkeypatch.setattr(w, "_run_after_exit", lambda what: pytest.fail("pas de redémarrage"))
    w.s_language.setCurrentIndex(w.s_language.findData("fr"))
    w.save_settings()
    assert not [d for d in dialogs if d[0] == "question"]


def test_syntax_help_mentions_vox_and_lang(window_factory):
    w = window_factory()
    assert "(vox:" in w.syntax_label.text() and "(lang:en)" in w.syntax_label.text()


def test_manual_dialog_copies(window_factory, qapp, audio_factory):
    from PySide6.QtWidgets import QApplication

    from saumon_tts.gui import ManualDialog

    w = window_factory()
    add_voice(w, audio_factory)
    text = w.manual_text()
    assert "(fart)" in text and "Saumon" in text and len(text) <= 500
    dlg = ManualDialog(w, text)
    assert f"{len(text)} / 500" in dlg.count.text()
    dlg.copy()
    assert QApplication.clipboard().text() == text
    dlg.edit.setPlainText("x" * 501)
    assert "501 / 500" in dlg.count.text()


def test_multi_live_twitch_kick_tiktok(window_factory, qapp, audio_factory, irc, fake_sd, fake_model, monkeypatch):
    """Multi-live : Twitch + Kick (+ TikTok vide = ignoré) en même temps, une seule file, pas de superposition."""
    from .fake_servers import FakeCentrifugoServer
    from .test_platforms import kick_data

    pusher = FakeCentrifugoServer()
    monkeypatch.setattr(gui_mod, "KickChatClient",
                        functools.partial(gui_mod.KickChatClient, ws_url=pusher.url, chatroom_id=9, token="t"))
    try:
        w = window_factory()
        add_voice(w, audio_factory, "Saumon")
        w.channel_edits["twitch"].setText("machaine")
        w.channel_edits["kick"].setText("https://kick.com/MaChaine")
        w.toggle_chat()
        assert set(w.chats) == {"twitch", "kick"}
        assert irc.expect("JOIN") == "JOIN #machaine"
        assert pusher.expect("subscribe")["subscribe"]["channel"] == "chatrooms.9.v2"
        assert pump(qapp, lambda: w.chat_status_labels["kick"].text() == "Connecté à machaine")
        saved = json.loads(config_mod.CONFIG_PATH.read_text())
        assert saved["kick"]["channel"] == "https://kick.com/MaChaine"

        fake_sd.play_seconds = 0.1
        for i in range(3):
            irc.send(f"@badges= :tw{i}!t@t PRIVMSG #machaine :!tts twitch {i}")
            pusher.send_event("chatrooms.9.v2", "App\\Events\\ChatMessageEvent", kick_data(f"Kick{i}", f"!tts kick {i}"))
        assert fake_sd.wait_played(6)
        assert fake_sd.overlaps == 0
        texts = sorted(c["text"] for c in fake_model.generate_calls)
        assert texts == sorted([f"twitch {i}" for i in range(3)] + [f"kick {i}" for i in range(3)])

        # un modo Kick coupe une lecture lancée depuis Twitch
        fake_sd.play_seconds = 30
        irc.send("@badges= :carl!c@c PRIVMSG #machaine :!tts un très long message")
        assert fake_sd.wait_played(7)
        pusher.send_event("chatrooms.9.v2", "App\\Events\\ChatMessageEvent", kick_data("Modo", "!ttsskip", ["moderator"]))
        assert pump(qapp, lambda: fake_sd.stops == 1)

        w.toggle_chat()
        assert w.chats == {} and w.connect_btn.text() == "Tout connecter"
        assert w.channel_edits["kick"].isEnabled()
    finally:
        pusher.close()


def test_connect_without_any_channel(window_factory, dialogs):
    w = window_factory()
    w.toggle_chat()
    assert w.chats == {}


def test_open_config_folder_button(window_factory, monkeypatch):
    opened = []
    monkeypatch.setattr(gui_mod.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    win = window_factory()
    win.open_config_dir()
    assert Path(opened[0]) == gui_mod.CONFIG_DIR
    assert gui_mod.CONFIG_DIR.name == "config"


# --------------------------------------------------------------------------- statut par plateforme
class FakeChatClient:
    """Client de chat sans réseau : se connecte tout de suite."""

    instances: list = []

    def __init__(self, channel, on_message, on_status=None):
        self.channel, self.on_status = channel, on_status
        self.state = gui_mod.DISCONNECTED
        FakeChatClient.instances.append(self)

    def start(self):
        self.state = gui_mod.CONNECTING
        self.on_status("Connexion...")
        self.state = gui_mod.CONNECTED
        self.on_status(f"Connecté à {self.channel}")

    def stop(self):
        self.state = gui_mod.DISCONNECTED
        self.on_status("Déconnecté")


def _color(w, platform):
    return w.chat_dots[platform].styleSheet()


def test_status_dots_and_individual_buttons(window_factory, qapp, audio_factory, monkeypatch):
    FakeChatClient.instances = []
    for cls in ("TwitchChatClient", "KickChatClient", "YouTubeChatClient", "TikTokChatClient"):
        monkeypatch.setattr(gui_mod, cls, FakeChatClient)
    green, red, yellow = (gui_mod.STATE_COLORS[s] for s in (gui_mod.CONNECTED, gui_mod.DISCONNECTED, gui_mod.EMPTY))
    w = window_factory(kick={"channel": "machaine"})
    add_voice(w, audio_factory)

    # jaune : vide (bouton grisé) ; rouge : rempli mais pas connecté
    assert yellow in _color(w, "twitch") and not w.chat_buttons["twitch"].isEnabled()
    assert red in _color(w, "kick") and w.chat_buttons["kick"].text() == "Connecter"
    w.channel_edits["twitch"].setText("montwitch")
    assert red in _color(w, "twitch") and w.chat_buttons["twitch"].isEnabled()

    # Kick seul
    w.chat_buttons["kick"].click()
    assert set(w.chats) == {"kick"}
    assert pump(qapp, lambda: green in _color(w, "kick"))
    assert w.chat_status_labels["kick"].text() == "Connecté à machaine"
    assert w.chat_buttons["kick"].text() == "Déconnecter" and not w.channel_edits["kick"].isEnabled()
    assert red in _color(w, "twitch") and w.channel_edits["twitch"].isEnabled()
    assert w.connect_btn.text() == "Tout déconnecter"

    # puis Twitch à côté
    w.chat_buttons["twitch"].click()
    assert set(w.chats) == {"kick", "twitch"}
    assert pump(qapp, lambda: green in _color(w, "twitch"))

    # on coupe Kick seulement
    old_kick = w.chats["kick"]
    w.chat_buttons["kick"].click()
    assert set(w.chats) == {"twitch"}
    qapp.processEvents()
    assert red in _color(w, "kick") and w.chat_status_labels["kick"].text() == "Déconnecté"
    assert green in _color(w, "twitch")

    # un message tardif de l'ancien client Kick ne change pas le nouveau
    w.chat_buttons["kick"].click()
    assert pump(qapp, lambda: green in _color(w, "kick"))
    w.bridge.chat_status.emit("kick", "Déconnecté", gui_mod.DISCONNECTED, old_kick)
    qapp.processEvents()
    assert green in _color(w, "kick") and w.chat_status_labels["kick"].text() == "Connecté à machaine"

    # attente / reconnexion : orange
    w.chats["kick"].state = gui_mod.WAITING
    w.chats["kick"].on_status("Reconnexion dans 2 s...")
    assert pump(qapp, lambda: gui_mod.STATE_COLORS[gui_mod.WAITING] in _color(w, "kick"))

    # tout déconnecter
    w.toggle_chat()
    assert w.chats == {} and w.connect_btn.text() == "Tout connecter"
    qapp.processEvents()
    assert red in _color(w, "kick") and red in _color(w, "twitch")
    w.channel_edits["twitch"].setText("")
    assert yellow in _color(w, "twitch") and not w.chat_buttons["twitch"].isEnabled()


def test_real_clients_report_their_state(qapp):
    from saumon_tts import chat_base
    from saumon_tts.twitch_chat import TwitchChatClient

    states = []
    tw = TwitchChatClient("x", lambda m: None, lambda t: states.append(tw.state))
    assert tw.state == gui_mod.DISCONNECTED
    tw._handle(":tmi JOIN #x")
    tw.stop()
    assert states == [gui_mod.CONNECTED, gui_mod.DISCONNECTED]

    class Offline(chat_base.ChatClientBase):
        label = "Test"
        offline_retry_s = 0.01

        def _connect_and_listen(self):
            self._stop.set()
            raise chat_base.OfflineError("Pas en live")

    seen = []
    c = Offline("x", lambda m: None, lambda t: seen.append(c.state))
    c._run()
    assert seen[:2] == [gui_mod.CONNECTING, gui_mod.WAITING]


# --------------------------------------------------------------------------- nettoyage des extraits
def _old_voice(tmp_path, noisy_audio, name="Saumon"):
    """Voix créée par une version d'avant la 0.3.2."""
    v = VoiceLibrary(tmp_path / "voices").create(name, [str(noisy_audio(f"{name}.wav"))], "fr", consent=True, engine="expressif")
    data = json.loads((v.folder / "meta.json").read_text(encoding="utf-8"))
    del data["cleaned"]
    (v.folder / "meta.json").write_text(json.dumps(data), encoding="utf-8")
    return v


def test_old_voices_cleaned_at_first_launch_only(window_factory, qapp, tmp_path, noisy_audio, dialogs,
                                                 fake_model, fake_separator, caplog):
    caplog.set_level(logging.INFO)
    for name in ("Ana", "Bob"):
        _old_voice(tmp_path, noisy_audio, name)
    w = window_factory()
    assert pump(qapp, lambda: w.library.to_clean() == [] and w.voice_busy.text() == ""
                and len(fake_model.analyze_calls) >= 2)
    assert all(v.cleaned and v.has_originals() for v in w.library.list())
    assert all(v.cond_path.exists() for v in w.library.list())  # réanalysées toutes seules
    assert "Extraits de « Ana » nettoyés" in w.log_view.toPlainText()
    assert not dialogs and w.cleaner._separator is None  # mémoire rendue
    fake_separator.made = []
    w2 = window_factory()
    pump(qapp, lambda: False, timeout=0.3)
    assert fake_separator.made == [] and w2.voice_busy.text() == ""


def test_failed_automatic_cleaning_is_silent_and_voice_still_works(
        window_factory, qapp, tmp_path, noisy_audio, dialogs, fake_separator, fake_sd):
    _old_voice(tmp_path, noisy_audio)
    fake_separator.broken = {"cpu", "cuda", "mps", "xpu"}
    w = window_factory()
    assert pump(qapp, lambda: "extraits d'origine gardés" in w.log_view.toPlainText())
    assert not dialogs and w.library.to_clean() == ["Saumon"]
    w.test_voice.setCurrentText("Saumon")
    w.test_text.setPlainText("toujours là")
    w.test_speak()
    assert pump(qapp, lambda: len(fake_sd.played) == 1)


def test_clean_and_restore_buttons(window_factory, qapp, noisy_audio, dialogs):
    w = window_factory()
    assert not w.clean_btn.isEnabled() and not w.restore_btn.isEnabled()
    v = w.library.create("Saumon", [str(noisy_audio())], "fr", consent=True)
    w._refresh_voices()
    w.voice_table.selectRow(0)
    assert w.clean_btn.isEnabled() and not w.restore_btn.isEnabled()
    w.clean_btn.click()
    assert pump(qapp, lambda: w.restore_btn.isEnabled() and w.voice_busy.text() == "")
    assert v.has_originals()
    w.restore_btn.click()
    assert pump(qapp, lambda: not w.restore_btn.isEnabled() and w.voice_busy.text() == "")
    assert not v.has_originals() and not dialogs


def test_clean_button_reports_failure(window_factory, qapp, noisy_audio, dialogs, fake_separator):
    w = window_factory()
    w.library.create("Saumon", [str(noisy_audio())], "fr", consent=True)
    w._refresh_voices()
    w.voice_table.selectRow(0)
    fake_separator.broken = {"cpu", "cuda", "mps", "xpu"}
    w.clean_btn.click()
    assert pump(qapp, lambda: any(title == "Nettoyage impossible" for _, title, _ in dialogs))


@pytest.mark.parametrize("checked", [True, False])
def test_new_voice_clean_checkbox(window_factory, qapp, noisy_audio, monkeypatch, checked):
    w = window_factory()
    path = str(noisy_audio())

    def fill(dlg):
        assert dlg.clean.isChecked()  # coché par défaut
        dlg.clean.setChecked(checked)
        dlg.name.setText("Saumon")
        dlg.add_paths([path])
        return QDialog.Accepted

    monkeypatch.setattr(gui_mod.NewVoiceDialog, "exec", fill)
    w.new_voice()
    assert pump(qapp, lambda: w.voice_table.rowCount() == 1)
    voice = w.library.get("Saumon")
    assert voice.cleaned is checked and voice.has_originals() is checked


# --------------------------------------------------------------------------- fichiers abîmés
def test_damaged_files_are_shown_at_startup(window_factory, dialogs, audio_factory, tmp_path):
    w = window_factory()
    folder = add_voice(w, audio_factory).folder
    (folder / "meta.json").write_text("", encoding="utf-8")
    config_mod.NOTICES[:] = [("unreadable", [], "config.abime-1.json"), ("values", ["tts.max_chars"], None)]
    w._refresh_voices()
    w.show_startup_notices()
    (shown,) = [d for d in dialogs if d[0] == "warning"]
    for expected in ("config.json", "config.abime-1.json", "tts.max_chars", str(folder)):
        assert expected in shown[2]
    w.show_startup_notices()  # les réglages : une seule fois
    assert "config.json" not in dialogs[-1][2]
    # La voix reste visible et peut être supprimée, sans toucher au reste.
    assert w.voice_table.rowCount() == 1 and "saumon" in w.voice_table.item(0, 0).text()
    w.voice_table.selectRow(0)
    assert w._selected_voice() is None
    w.delete_voice()
    assert not folder.exists() and w.voice_table.rowCount() == 0


def test_no_message_when_everything_is_fine(window_factory, dialogs):
    config_mod.NOTICES.clear()
    window_factory().show_startup_notices()
    assert not dialogs


def test_unfinished_installation_is_offered_again(window_factory, dialogs, monkeypatch, tmp_path):
    w = window_factory()
    monkeypatch.setattr(gui_mod.updater, "APP_ROOT", tmp_path)
    ran = []
    monkeypatch.setattr(w, "_run_after_exit", ran.append)
    (tmp_path / "data").mkdir()
    mark = tmp_path / gui_mod.pending.INSTALL_MARK
    mark.write_text("", encoding="utf-8")
    w.show_startup_notices()
    assert "pas terminée" in dialogs[-1][2] and "install" in dialogs[-1][2] and ".bat" not in dialogs[-1][2]
    assert ran == (["install"] if gui_mod.sys.platform == "win32" else [])
    mark.unlink()
    dialogs.clear()
    w.show_startup_notices()
    assert not dialogs


@pytest.mark.skipif(gui_mod.sys.platform != "win32", reason="Windows")
def test_old_bat_files_give_way_to_the_shortcut(window_factory, dialogs, monkeypatch, tmp_path):
    w = window_factory()
    desktop = tmp_path / "Bureau"
    desktop.mkdir()
    root = tmp_path / "app"
    (root / "python").mkdir(parents=True)
    (root / "python" / "pythonw.exe").write_text("")
    (root / "lancer.bat").write_text("@echo off")
    monkeypatch.setattr(gui_mod.updater, "APP_ROOT", root)
    monkeypatch.setattr(gui_mod.QStandardPaths, "writableLocation", lambda *a: str(desktop))
    w.show_startup_notices()
    assert "raccourci" in dialogs[-1][2] and not (root / "lancer.bat").exists()
    assert (root / "Saumon-TTS.lnk").is_file() and (desktop / "Saumon-TTS.lnk").is_file()


def test_repair_button(window_factory, dialogs, monkeypatch):
    w = window_factory()
    ran = []
    monkeypatch.setattr(w, "_run_after_exit", ran.append)
    w.repair()
    assert "conservés" in dialogs[-1][2]
    assert ran == (["install"] if gui_mod.sys.platform == "win32" else [])


# --------------------------------------------------------------------------- sortie gardée ouverte
def _kept_open(w, qapp, audio_factory, fake_sd):
    """Un message joué sur la sortie gardée ouverte, puis plus rien en cours."""
    add_voice(w, audio_factory)
    w.s_keep_open.setChecked(True)
    w.save_settings()
    w.test_voice.setCurrentText("Saumon")
    w.test_text.setPlainText("Ceci est un test")
    w.test_speak()
    assert pump(qapp, lambda: fake_sd.streams and not w.queue._jobs)
    return fake_sd.streams[0]


def test_unchecking_keep_open_closes_the_output_at_once(window_factory, qapp, audio_factory, fake_sd):
    """Option décochée puis enregistrée au repos : la sortie est rendue tout de suite, sans
    attendre un prochain message (anomalie de la 0.4.5)."""
    w = window_factory()
    stream = _kept_open(w, qapp, audio_factory, fake_sd)
    assert not stream.closed
    w.s_keep_open.setChecked(False)
    w.save_settings()
    assert stream.closed and fake_sd.still_open() == []


def test_volume_change_keeps_the_output_open(window_factory, qapp, audio_factory, fake_sd):
    w = window_factory()
    stream = _kept_open(w, qapp, audio_factory, fake_sd)
    w.s_volume.setValue(40)
    w.s_speed.setValue(1.2)
    w.save_settings()
    assert not stream.closed and len(fake_sd.opened) == 1


def test_output_change_closes_the_old_output(window_factory, qapp, audio_factory, fake_sd):
    w = window_factory()
    stream = _kept_open(w, qapp, audio_factory, fake_sd)
    w.s_device.setCurrentIndex(w.s_device.findData("Câble virtuel (FakeAPI)"))
    w.save_settings()
    assert stream.closed and fake_sd.still_open() == []
    w.test_speak()
    assert pump(qapp, lambda: len(fake_sd.streams) == 2 and not w.queue._jobs)
    assert fake_sd.streams[1].entry["device"] == 2 and fake_sd.still_open() == [fake_sd.streams[1]]
