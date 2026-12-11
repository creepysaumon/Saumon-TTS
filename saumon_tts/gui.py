"""Interface graphique (PySide6)."""

from __future__ import annotations

import logging
import sys
import threading
import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QFont, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import __version__
from .audio_io import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
from .commands import PERMISSION_LEVELS, CommandProcessor, TTSRequest
from .config import load_config, save_config
from .engine import LICENSE_URL, TTSEngine
from .paths import ASSETS_DIR, DATA_DIR
from .player import SpeechQueue, list_output_devices
from .twitch_chat import ChatMessage, TwitchChatClient
from .voices import LANGUAGES, VoiceLibrary

log = logging.getLogger(__name__)

CONSENT_TEXT = (
    "⚠ Ne clone que des voix de personnes qui ont donné leur accord (ta propre voix, "
    "celle d'un ami consentant, d'un comédien sous contrat...). Imiter quelqu'un sans "
    "son accord peut être illégal et est interdit par les règles de Twitch."
)


class Bridge(QObject):
    """Transporte les événements des threads de travail vers l'interface."""

    event = Signal(str, str)        # type, texte
    log_line = Signal(str)
    chat_status = Signal(str)
    model_status = Signal(str)
    voice_created = Signal(str, str)  # nom, erreur ("" si ok)


class QtLogHandler(logging.Handler):
    def __init__(self, bridge: Bridge):
        super().__init__()
        self.bridge = bridge
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.bridge.log_line.emit(self.format(record))
        except RuntimeError:
            pass


# ----------------------------------------------------------------------------- dialogs
class NewVoiceDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Nouvelle voix")
        self.setMinimumWidth(520)
        self.files: list[str] = []

        self.name = QLineEdit()
        self.name.setPlaceholderText("ex. Saumon (sera utilisé dans « !tts saumon: ... »)")
        self.language = QComboBox()
        for code, label in LANGUAGES.items():
            self.language.addItem(f"{label} ({code})", code)
        self.file_list = QListWidget()
        self.file_list.setMinimumHeight(90)
        add_btn = QPushButton("Ajouter des fichiers audio ou vidéo...")
        add_btn.clicked.connect(self._add_files)
        clear_btn = QPushButton("Vider")
        clear_btn.clicked.connect(self._clear_files)
        self.consent = QCheckBox(
            "Je confirme que la personne dont c'est la voix a donné son accord\n"
            "pour être clonée et utilisée en TTS sur mon stream."
        )
        warn = QLabel(CONSENT_TEXT)
        warn.setWordWrap(True)
        warn.setStyleSheet("color:#b35c00")
        tips = QLabel(
            "Conseil : 15 à 60 s de parole claire, sans musique ni bruit de fond, "
            "une seule personne. Plusieurs extraits améliorent la ressemblance."
        )
        tips.setWordWrap(True)

        btn_row = QHBoxLayout()
        btn_row.addWidget(add_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch()

        form = QFormLayout()
        form.addRow("Nom", self.name)
        form.addRow("Langue parlée", self.language)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Créer la voix")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel(
            "Extraits audio ou vidéo (mp3, wav, flac, ogg, opus, m4a, aac, wma, mp4, mkv, "
            "webm...). Tu peux aussi glisser-déposer les fichiers ici."
        ))
        lay.addWidget(self.file_list)
        lay.addLayout(btn_row)
        lay.addWidget(tips)
        lay.addWidget(warn)
        lay.addWidget(self.consent)
        lay.addWidget(buttons)

        self.setAcceptDrops(True)

    def _add_files(self):
        audio = " ".join(f"*.{e}" for e in AUDIO_EXTENSIONS)
        video = " ".join(f"*.{e}" for e in VIDEO_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(
            self, "Extraits audio ou vidéo", "",
            f"Audio et vidéo ({audio} {video});;Audio ({audio});;Vidéo ({video});;Tous les fichiers (*)",
        )
        self.add_paths(files)

    def add_paths(self, paths):
        for f in paths:
            if f and f not in self.files:
                self.files.append(f)
                self.file_list.addItem(f)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_paths([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])
        event.acceptProposedAction()

    def _clear_files(self):
        self.files.clear()
        self.file_list.clear()

    def _accept(self):
        if not self.name.text().strip():
            QMessageBox.warning(self, "Nom manquant", "Donne un nom à la voix.")
        elif not self.files:
            QMessageBox.warning(self, "Audio manquant", "Ajoute au moins un fichier audio.")
        elif not self.consent.isChecked():
            QMessageBox.warning(self, "Accord requis", CONSENT_TEXT)
        else:
            self.accept()


# ----------------------------------------------------------------------------- main window
COMPUTE_CHOICES = (
    ("Automatique (meilleur GPU disponible)", "auto"),
    ("GPU NVIDIA ou AMD (CUDA / ROCm)", "cuda"),
    ("GPU Intel Arc (XPU)", "xpu"),
    ("GPU Apple Silicon (Metal)", "mps"),
    ("Processeur (lent)", "cpu"),
)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Saumon-TTS {__version__}")
        self.resize(980, 680)

        self.config = load_config()
        self.bridge = Bridge()
        self.library = VoiceLibrary()
        self.engine = TTSEngine(self.config["model"].get("device", "auto"))
        self.engine.on_device_change = lambda label: self.bridge.model_status.emit(
            f"Modèle : le GPU a échoué, passage sur {label}"
        )
        self.queue = SpeechQueue(self.engine, self.library, lambda: self.config, self.bridge.event.emit)
        self.processor = CommandProcessor(lambda: self.config, self.library.names)
        self.chat: TwitchChatClient | None = None
        self._model_loading = False

        handler = QtLogHandler(self.bridge)
        logging.getLogger().addHandler(handler)

        tabs = QTabWidget()
        tabs.addTab(self._build_twitch_tab(), "Twitch")
        tabs.addTab(self._build_voices_tab(), "Voix")
        tabs.addTab(self._build_test_tab(), "Tester")
        tabs.addTab(self._build_settings_tab(), "Paramètres")
        tabs.addTab(self._build_log_tab(), "Journal")
        self.setCentralWidget(tabs)

        self.model_label = QLabel("Modèle : non chargé")
        self.statusBar().addPermanentWidget(self.model_label)

        quit_action = QAction("Quitter", self)
        quit_action.triggered.connect(self.close)
        self.menuBar().addMenu("Fichier").addAction(quit_action)

        self.bridge.event.connect(self._on_event)
        self.bridge.log_line.connect(self.log_view.appendPlainText)
        self.bridge.chat_status.connect(self._on_chat_status)
        self.bridge.model_status.connect(self.model_label.setText)
        self.bridge.voice_created.connect(self._on_voice_created)

        self._refresh_voices()
        if self.config["model"].get("license_accepted"):
            self.load_model_async()
        if self.config["twitch"].get("auto_connect") and self.config["twitch"].get("channel"):
            self.toggle_chat()

    # ---------------------------------------------------------------- tabs
    def _build_twitch_tab(self) -> QWidget:
        w = QWidget()
        self.channel_edit = QLineEdit(self.config["twitch"].get("channel", ""))
        self.channel_edit.setPlaceholderText("nom de ta chaîne Twitch")
        self.channel_edit.editingFinished.connect(self._save_twitch_fields)
        self.connect_btn = QPushButton("Se connecter au chat")
        self.connect_btn.clicked.connect(self.toggle_chat)
        self.chat_status_label = QLabel("Déconnecté")
        self.auto_connect = QCheckBox("Se connecter au démarrage")
        self.auto_connect.setChecked(bool(self.config["twitch"].get("auto_connect")))
        self.auto_connect.toggled.connect(self._save_twitch_fields)

        top = QHBoxLayout()
        top.addWidget(QLabel("Chaîne :"))
        top.addWidget(self.channel_edit, 1)
        top.addWidget(self.connect_btn)

        self.now_label = QLabel("—")
        self.now_label.setWordWrap(True)
        f = QFont()
        f.setPointSize(11)
        self.now_label.setFont(f)
        self.queue_label = QLabel("En attente : 0")

        skip_btn = QPushButton("⏭ Passer")
        skip_btn.clicked.connect(self.queue.skip)
        clear_btn = QPushButton("🗑 Vider la file")
        clear_btn.clicked.connect(self.queue.clear)
        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._toggle_pause)
        self.enabled_box = QCheckBox("TTS activé")
        self.enabled_box.setChecked(True)
        self._tts_enabled = True
        self.enabled_box.toggled.connect(lambda on: setattr(self, "_tts_enabled", on))

        ctl = QHBoxLayout()
        for b in (self.enabled_box, self.pause_btn, skip_btn, clear_btn):
            ctl.addWidget(b)
        ctl.addStretch()
        ctl.addWidget(self.queue_label)

        self.events_view = QPlainTextEdit()
        self.events_view.setReadOnly(True)
        self.events_view.setMaximumBlockCount(2000)

        self.syntax_label = QLabel()
        self.syntax_label.setWordWrap(True)
        self._update_syntax_help()

        lay = QVBoxLayout(w)
        lay.addLayout(top)
        lay.addWidget(self.auto_connect)
        lay.addWidget(self.chat_status_label)
        lay.addWidget(self.syntax_label)
        box = QGroupBox("Lecture en cours")
        bl = QVBoxLayout(box)
        bl.addWidget(self.now_label)
        lay.addWidget(box)
        lay.addLayout(ctl)
        lay.addWidget(self.events_view, 1)
        return w

    def _build_voices_tab(self) -> QWidget:
        w = QWidget()
        self.voice_table = QTableWidget(0, 3)
        self.voice_table.setHorizontalHeaderLabels(["Nom", "Langue", "Durée des extraits"])
        self.voice_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.voice_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.voice_table.setEditTriggers(QTableWidget.NoEditTriggers)

        new_btn = QPushButton("➕ Nouvelle voix depuis des mp3...")
        new_btn.clicked.connect(self.new_voice)
        del_btn = QPushButton("Supprimer")
        del_btn.clicked.connect(self.delete_voice)
        default_btn = QPushButton("Définir par défaut")
        default_btn.clicked.connect(self.set_default_voice)
        self.voice_busy = QLabel("")

        row = QHBoxLayout()
        for b in (new_btn, default_btn, del_btn):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(self.voice_busy)

        warn = QLabel(CONSENT_TEXT)
        warn.setWordWrap(True)
        warn.setStyleSheet("color:#b35c00")

        lay = QVBoxLayout(w)
        lay.addWidget(warn)
        lay.addLayout(row)
        lay.addWidget(self.voice_table, 1)
        return w

    def _build_test_tab(self) -> QWidget:
        w = QWidget()
        self.test_voice = QComboBox()
        self.test_text = QPlainTextEdit("Salut le chat ! Ceci est un test de Saumon TTS.")
        play = QPushButton("▶ Lire")
        play.clicked.connect(self.test_speak)
        sim = QLineEdit()
        sim.setPlaceholderText("Simuler un message du chat, ex. !tts saumon: bonjour")
        sim.returnPressed.connect(lambda: self._simulate_chat(sim.text()))
        lay = QVBoxLayout(w)
        form = QFormLayout()
        form.addRow("Voix", self.test_voice)
        lay.addLayout(form)
        lay.addWidget(self.test_text, 1)
        lay.addWidget(play)
        lay.addWidget(QLabel("Simulation du chat (comme si tu écrivais en tant que streamer) :"))
        lay.addWidget(sim)
        return w

    def _build_settings_tab(self) -> QWidget:
        w = QWidget()
        t, a, m = self.config["tts"], self.config["audio"], self.config["model"]
        self.s_command = QLineEdit(t["command"])
        self.s_skip = QLineEdit(t.get("skip_command", ""))
        self.s_default_voice = QComboBox()
        self.s_allow_choice = QCheckBox("Les viewers peuvent choisir la voix (« !tts voix: texte »)")
        self.s_allow_choice.setChecked(t.get("allow_voice_choice", True))
        self.s_permission = QComboBox()
        for key, label in PERMISSION_LEVELS.items():
            self.s_permission.addItem(label, key)
        self.s_permission.setCurrentIndex(list(PERMISSION_LEVELS).index(t.get("permission", "everyone")))
        self.s_max_chars = QSpinBox(maximum=1000)
        self.s_max_chars.setValue(int(t.get("max_chars", 200)))
        self.s_cooldown = QSpinBox(maximum=3600, suffix=" s")
        self.s_cooldown.setValue(int(t.get("user_cooldown_s", 15)))
        self.s_max_queue = QSpinBox(maximum=200)
        self.s_max_queue.setValue(int(t.get("max_queue", 10)))
        self.s_read_user = QCheckBox("Lire le pseudo avant le message")
        self.s_read_user.setChecked(t.get("read_username", False))
        self.s_strip_emotes = QCheckBox("Ignorer les emotes")
        self.s_strip_emotes.setChecked(t.get("strip_emotes", True))
        self.s_strip_links = QCheckBox("Ignorer les liens")
        self.s_strip_links.setChecked(t.get("strip_links", True))
        self.s_ignored = QLineEdit(", ".join(t.get("ignored_users", [])))
        self.s_banned = QLineEdit(", ".join(t.get("banned_words", [])))

        self.s_device = QComboBox()
        self.s_device.addItem("Périphérique par défaut du système", None)
        try:
            for idx, name in list_output_devices():
                self.s_device.addItem(name, idx)
        except Exception as exc:
            log.error("Impossible de lister les sorties audio : %s", exc)
        i = self.s_device.findData(a.get("output_device"))
        self.s_device.setCurrentIndex(max(0, i))
        self.s_volume = QSpinBox(maximum=150, suffix=" %")
        self.s_volume.setValue(int(round(float(a.get("volume", 0.9)) * 100)))
        self.s_speed = QDoubleSpinBox(minimum=0.5, maximum=2.0, singleStep=0.1)
        self.s_speed.setValue(float(a.get("speed", 1.0)))
        self.s_temp = QDoubleSpinBox(minimum=0.1, maximum=1.5, singleStep=0.05)
        self.s_temp.setValue(float(a.get("temperature", 0.7)))
        self.s_compute = QComboBox()
        for label, key in COMPUTE_CHOICES:
            self.s_compute.addItem(label, key)
        self.s_compute.setCurrentIndex(max(0, self.s_compute.findData(m.get("device", "auto"))))

        g1 = QGroupBox("Commande du chat")
        f1 = QFormLayout(g1)
        f1.addRow("Commande TTS", self.s_command)
        f1.addRow("Commande pour passer (modos)", self.s_skip)
        f1.addRow("Voix par défaut", self.s_default_voice)
        f1.addRow("", self.s_allow_choice)
        f1.addRow("Qui peut l'utiliser", self.s_permission)
        f1.addRow("Longueur max. (caractères)", self.s_max_chars)
        f1.addRow("Délai par viewer", self.s_cooldown)
        f1.addRow("Taille max. de la file", self.s_max_queue)
        f1.addRow("", self.s_read_user)
        f1.addRow("", self.s_strip_emotes)
        f1.addRow("", self.s_strip_links)
        f1.addRow("Utilisateurs ignorés", self.s_ignored)
        f1.addRow("Mots interdits", self.s_banned)

        g2 = QGroupBox("Audio et modèle")
        f2 = QFormLayout(g2)
        f2.addRow("Sortie audio", self.s_device)
        f2.addRow("Volume", self.s_volume)
        f2.addRow("Vitesse", self.s_speed)
        f2.addRow("Expressivité (température)", self.s_temp)
        f2.addRow("Calcul", self.s_compute)

        save = QPushButton("💾 Enregistrer")
        save.clicked.connect(self.save_settings)

        cols = QHBoxLayout()
        cols.addWidget(g1, 3)
        right = QVBoxLayout()
        right.addWidget(g2)
        right.addStretch()
        right.addWidget(save)
        cols.addLayout(right, 2)
        lay = QVBoxLayout(w)
        lay.addLayout(cols)
        return w

    def _build_log_tab(self) -> QWidget:
        w = QWidget()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        lay = QVBoxLayout(w)
        lay.addWidget(self.log_view)
        return w

    # ---------------------------------------------------------------- model
    def ensure_license(self) -> bool:
        if self.config["model"].get("license_accepted"):
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Licence du modèle XTTS-v2")
        box.setTextFormat(Qt.RichText)
        box.setText(
            "Saumon-TTS utilise le modèle <b>XTTS-v2</b> de Coqui (environ 1,8 Go, "
            "téléchargé une seule fois).<br><br>Ce modèle est distribué sous la "
            f"<a href='{LICENSE_URL}'>Coqui Public Model License</a>, qui autorise "
            "uniquement un usage <b>non commercial</b>.<br><br>Acceptes-tu cette licence ?"
        )
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        if box.exec() != QMessageBox.Yes:
            return False
        self.config["model"]["license_accepted"] = True
        save_config(self.config)
        return True

    def load_model_async(self):
        if self.engine.loaded or self._model_loading:
            return
        if not self.ensure_license():
            return
        self._model_loading = True
        self.bridge.model_status.emit("Modèle : chargement (premier lancement : téléchargement)...")

        def work():
            try:
                t0 = time.time()
                self.engine.load()
                self.bridge.model_status.emit(
                    f"Modèle : prêt sur {self.engine.device_label} ({time.time() - t0:.0f} s)"
                )
            except Exception as exc:
                log.exception("Chargement du modèle impossible")
                self.bridge.model_status.emit(f"Modèle : erreur ({exc})")
            finally:
                self._model_loading = False

        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------------- voices
    def _refresh_voices(self):
        voices = self.library.list()
        default = self.config["tts"].get("default_voice", "")
        self.voice_table.setRowCount(len(voices))
        for r, v in enumerate(voices):
            name = v.name + ("  ★ (par défaut)" if v.name == default else "")
            self.voice_table.setItem(r, 0, QTableWidgetItem(name))
            self.voice_table.setItem(r, 1, QTableWidgetItem(LANGUAGES.get(v.language, v.language)))
            self.voice_table.setItem(r, 2, QTableWidgetItem(f"{v.duration:.0f} s, {len(v.samples)} fichier(s)"))
            self.voice_table.item(r, 0).setData(Qt.UserRole, v.name)
        names = [v.name for v in voices]
        for combo, current in ((self.test_voice, self.test_voice.currentText()), (self.s_default_voice, default)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if current in names:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        self._update_syntax_help()

    def _selected_voice(self) -> str | None:
        row = self.voice_table.currentRow()
        if row < 0:
            return None
        return self.voice_table.item(row, 0).data(Qt.UserRole)

    def new_voice(self):
        if not self.ensure_license():
            return
        dlg = NewVoiceDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        name, files = dlg.name.text().strip(), list(dlg.files)
        language = dlg.language.currentData()
        self.voice_busy.setText(f"Création de « {name} »...")

        def work():
            try:
                voice = self.library.create(name, files, language, consent=True)
                log.info("Voix « %s » créée (%.0f s d'audio)", voice.name, voice.duration)
                self.load_model_blocking()
                self.engine.prepare_voice(voice)
                self.bridge.voice_created.emit(voice.name, "")
            except Exception as exc:
                log.exception("Création de voix impossible")
                self.bridge.voice_created.emit(name, str(exc) or type(exc).__name__)

        threading.Thread(target=work, daemon=True).start()

    def load_model_blocking(self):
        if not self.engine.loaded:
            self.bridge.model_status.emit("Modèle : chargement...")
            self.engine.load()
            self.bridge.model_status.emit(f"Modèle : prêt sur {self.engine.device_label}")

    def _on_voice_created(self, name: str, error: str):
        self.voice_busy.setText("")
        if error:
            QMessageBox.warning(self, "Voix non créée", error)
        else:
            if not self.config["tts"].get("default_voice"):
                self.config["tts"]["default_voice"] = name
                save_config(self.config)
            self.statusBar().showMessage(f"Voix « {name} » prête", 5000)
        self._refresh_voices()

    def delete_voice(self):
        name = self._selected_voice()
        if not name:
            return
        if QMessageBox.question(self, "Supprimer", f"Supprimer la voix « {name} » ?") != QMessageBox.Yes:
            return
        voice = self.library.get(name)
        if voice:
            self.engine.forget_voice(voice)
        self.library.delete(name)
        if self.config["tts"].get("default_voice") == name:
            self.config["tts"]["default_voice"] = ""
            save_config(self.config)
        self._refresh_voices()

    def set_default_voice(self):
        name = self._selected_voice()
        if name:
            self.config["tts"]["default_voice"] = name
            save_config(self.config)
            self._refresh_voices()

    # ---------------------------------------------------------------- test
    def test_speak(self):
        voice = self.test_voice.currentText()
        text = self.test_text.toPlainText().strip()
        if not voice:
            QMessageBox.information(self, "Aucune voix", "Crée d'abord une voix dans l'onglet Voix.")
            return
        if text and self.ensure_license():
            self.load_model_async()
            self.queue.add(TTSRequest("test", "Test", voice, text))

    def _simulate_chat(self, text: str):
        channel = self.channel_edit.text().strip().lower() or "moi"
        msg = ChatMessage(channel, channel, text, channel, {"badges": "broadcaster/1"})
        self._handle_chat(msg)

    # ---------------------------------------------------------------- twitch
    def _save_twitch_fields(self):
        self.config["twitch"]["channel"] = self.channel_edit.text().strip().lstrip("#").lower()
        self.config["twitch"]["auto_connect"] = self.auto_connect.isChecked()
        save_config(self.config)

    def toggle_chat(self):
        if self.chat and self.chat.running:
            self.chat.stop()
            self.chat = None
            self.connect_btn.setText("Se connecter au chat")
            self.channel_edit.setEnabled(True)
            return
        self._save_twitch_fields()
        channel = self.config["twitch"]["channel"]
        if not channel:
            QMessageBox.information(self, "Chaîne", "Indique le nom de ta chaîne Twitch.")
            return
        if not self.library.names():
            QMessageBox.information(self, "Aucune voix", "Crée d'abord une voix dans l'onglet Voix.")
        self.load_model_async()
        self.chat = TwitchChatClient(channel, self._handle_chat, self.bridge.chat_status.emit)
        self.chat.start()
        self.connect_btn.setText("Se déconnecter")
        self.channel_edit.setEnabled(False)

    def _handle_chat(self, msg: ChatMessage):
        """Appelé depuis le thread du chat."""
        if not self._tts_enabled:
            return
        if self.processor.is_skip(msg):
            self.queue.skip()
            self.bridge.event.emit("info", f"{msg.display_name} a passé le message en cours")
            return
        req, reason = self.processor.process(msg)
        if req:
            self.queue.add(req)
        elif reason:
            self.bridge.event.emit("info", f"Ignoré : {reason}")

    def _on_chat_status(self, text: str):
        self.chat_status_label.setText(text)
        log.info("Twitch : %s", text)

    def _toggle_pause(self, paused: bool):
        self.queue.set_paused(paused)
        self.pause_btn.setText("▶ Reprendre" if paused else "⏸ Pause")

    def _on_event(self, kind: str, text: str):
        if kind == "speaking":
            self.now_label.setText(text)
        elif kind == "idle":
            self.now_label.setText("—")
        if text:
            prefix = {"error": "❌ ", "speaking": "🔊 "}.get(kind, "")
            self.events_view.appendPlainText(time.strftime("%H:%M:%S  ") + prefix + text)
        if kind == "error":
            log.error(text)
            self.statusBar().showMessage("❌ " + text, 15000)
        self.queue_label.setText(f"En attente : {self.queue.pending()}")

    def _update_syntax_help(self):
        cmd = self.config["tts"]["command"]
        names = self.library.names()
        example = names[0].lower() if names else "nomdelavoix"
        txt = f"Syntaxe dans le chat : <b>{cmd} ton message</b> (voix par défaut)"
        if self.config["tts"].get("allow_voice_choice", True):
            txt += f" ou <b>{cmd} {example}: ton message</b>"
        if names:
            txt += "<br>Voix disponibles : " + ", ".join(names)
        self.syntax_label.setText(txt)

    # ---------------------------------------------------------------- settings
    def save_settings(self):
        t, a, m = self.config["tts"], self.config["audio"], self.config["model"]
        command = self.s_command.text().strip()
        if not command or " " in command:
            QMessageBox.warning(self, "Commande", "La commande doit être un seul mot, ex. !tts")
            return
        t["command"] = command
        t["skip_command"] = self.s_skip.text().strip()
        t["default_voice"] = self.s_default_voice.currentText()
        t["allow_voice_choice"] = self.s_allow_choice.isChecked()
        t["permission"] = self.s_permission.currentData()
        t["max_chars"] = self.s_max_chars.value()
        t["user_cooldown_s"] = self.s_cooldown.value()
        t["max_queue"] = self.s_max_queue.value()
        t["read_username"] = self.s_read_user.isChecked()
        t["strip_emotes"] = self.s_strip_emotes.isChecked()
        t["strip_links"] = self.s_strip_links.isChecked()
        t["ignored_users"] = [u.strip().lower() for u in self.s_ignored.text().split(",") if u.strip()]
        t["banned_words"] = [u.strip() for u in self.s_banned.text().split(",") if u.strip()]
        a["output_device"] = self.s_device.currentData()
        a["volume"] = self.s_volume.value() / 100
        a["speed"] = round(self.s_speed.value(), 2)
        a["temperature"] = round(self.s_temp.value(), 2)
        new_dev = self.s_compute.currentData()
        restart = new_dev != m.get("device", "auto") and self.engine.loaded
        m["device"] = new_dev
        save_config(self.config)
        self._refresh_voices()
        msg = "Paramètres enregistrés."
        if restart:
            msg += " Le changement de calcul (GPU/processeur) sera pris en compte au prochain lancement."
        self.statusBar().showMessage(msg, 6000)

    def closeEvent(self, event):
        if self.chat:
            self.chat.stop()
        super().closeEvent(event)


def run() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(DATA_DIR / "saumon-tts.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    if sys.platform == "win32":
        # Sans cela, la barre des tâches affiche l'icône de Python au lieu de la nôtre.
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SaumonTTS.App")
        except Exception:
            pass
    app = QApplication([])
    app.setApplicationName("Saumon-TTS")
    app.setWindowIcon(QIcon(str(ASSETS_DIR / "icon.png")))
    win = MainWindow()
    win.show()
    return app.exec()
