"""Interface graphique (PySide6)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QFont, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import __version__, download, i18n, pending, styles, updater, windows_install
from . import update_dialog
from . import chat_base, cleanup
from . import config as config_mod
from .audio_io import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, save_mp3
from .commands import PERMISSION_LEVELS, CommandProcessor, TTSRequest
from .config import load_config, save_config
from . import classic as classic_mod
from . import engine as engine_mod
from . import light as light_mod
from .engine import SAMPLE_RATE, Cancelled, TTSEngine
from .errors import explain
from .i18n import tr
from .manual import MAX_CHARS, build_manual
from . import paths
from .paths import ASSETS_DIR, CONFIG_DIR, LOG_PATH
from .player import SpeechQueue, find_output, list_output_devices
from .voice_service import VoiceService
from .chat_base import CONNECTED, CONNECTING, DISCONNECTED, WAITING, ChatMessage
# Clients lus par leur nom dans PLATFORMS (les tests les remplacent ici).
from .kick_chat import KickChatClient  # noqa: F401
from .tiktok_chat import TikTokChatClient  # noqa: F401
from .twitch_chat import TwitchChatClient  # noqa: F401
from .youtube_chat import YouTubeChatClient  # noqa: F401
from .voices import (
    ENGINE_CLASSIC, ENGINE_EXPRESSIVE, ENGINE_LIGHT, ENGINES, LANGUAGES, VoiceLibrary, remove_tree,
    voice_key,
)

log = logging.getLogger(__name__)

# plateforme -> (nom affiché, nom de la classe du client de chat)
PLATFORMS = {
    "twitch": ("Twitch", "TwitchChatClient"),
    "kick": ("Kick", "KickChatClient"),
    "youtube": ("YouTube", "YouTubeChatClient"),
    "tiktok": ("TikTok", "TikTokChatClient"),
}

# Pastille d'état de chaque plateforme dans l'onglet Chat
EMPTY = "empty"  # aucune chaîne indiquée
STATE_COLORS = {
    CONNECTED: "#1a7f37",     # vert
    CONNECTING: "#f08c00",    # orange
    WAITING: "#f08c00",       # orange
    DISCONNECTED: "#d1242f",  # rouge
    EMPTY: "#f2c200",         # jaune
}

CONSENT_TEXT = (
    "⚠ Ne clone que des voix de personnes qui ont donné leur accord (ta propre voix, "
    "celle d'un ami consentant, d'un comédien sous contrat...). Imiter quelqu'un sans "
    "son accord peut être illégal et est interdit par les règles de Twitch."
)

ENGINE_LABELS = {
    ENGINE_LIGHT: "Léger : le moins gourmand en mémoire graphique",
    ENGINE_CLASSIC: "Classique : parfois plus fidèle à la voix",
    ENGINE_EXPRESSIVE: "Expressif : intonations et émotions plus marquées",
}
ENGINE_SHORT = {ENGINE_LIGHT: "Léger", ENGINE_CLASSIC: "Classique", ENGINE_EXPRESSIVE: "Expressif"}
ENGINE_HELP = (
    "Léger (conseillé) : le moins gourmand en mémoire graphique, 10 langues (les autres sont lues en "
    "anglais). Il ne joue une émotion que si la voix a un extrait de cette émotion, sinon il garde la"
    " voix normale. Expressif : émotions plus marquées, 23 langues, demande 1 à 2 Go libres sur la "
    "carte graphique. Classique : parfois plus fidèle à certaines voix, 17 langues (les "
    "autres sont lues en anglais), usage non commercial. Le moteur se change à tout moment dans la "
    "colonne « Moteur »."
)
CLEAN_NOTE = (
    "La musique et le bruit de fond des extraits sont retirés automatiquement. « Remettre les "
    "originaux » annule ce nettoyage pour la voix sélectionnée."
)


CLEAN_LABEL = "Nettoyer les extraits (retirer la musique et le bruit de fond)"
CLEAN_HELP = (
    "Garde seulement la voix. Un extrait déjà propre n'est pas modifié, et l'original est toujours "
    "conservé : « Remettre les originaux » annule le nettoyage."
)


def clean_checkbox() -> QCheckBox:
    box = QCheckBox(tr(CLEAN_LABEL))
    box.setToolTip(tr(CLEAN_HELP))
    box.setChecked(True)
    return box


class Bridge(QObject):
    """Transporte les événements des threads de travail vers l'interface."""

    event = Signal(str, str)        # type, texte
    log_line = Signal(str)
    chat_status = Signal(str, str, str, object)  # plateforme, texte, état, client
    model_status = Signal(str)
    download = Signal(int, str)       # pour cent (-1 : fini), taille en Go
    voice_created = Signal(str, str, str)  # nom, erreur ("" si ok), moteur pas encore prêt (idem)
    engine_changed = Signal(str, str)      # message, moteur pas encore prêt ("" si ok)
    update_checked = Signal(object, str, bool)  # ReleaseInfo ou None, erreur, demandé par l'utilisateur
    update_progress = Signal(str)
    update_done = Signal(object, str)  # UpdateResult ou None, erreur
    style_saved = Signal(str, str)  # message, erreur ("" si ok)
    voice_cleaned = Signal(str, str, bool)  # message, erreur ("" si ok), demandé par l'utilisateur
    cleaning = Signal(str)  # nettoyage en cours ("" : fini)
    mp3_exported = Signal(str, str)  # fichier, erreur ("" si ok)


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


class EngineCombo(QComboBox):
    """Choix du moteur, sur la ligne d'une voix."""

    def __init__(self):
        super().__init__()
        for code in ENGINES:
            self.addItem(tr(ENGINE_SHORT[code]), code)
        self.setToolTip(tr(ENGINE_HELP))
        self.voice = ""

    def wheelEvent(self, event):
        event.ignore()  # faire défiler la liste ne doit pas changer un moteur au passage


# ----------------------------------------------------------------------------- dialogs
class NewVoiceDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Nouvelle voix"))
        self.setMinimumWidth(520)
        self.files: list[str] = []

        self.name = QLineEdit()
        self.name.setPlaceholderText(tr("ex. Saumon (sera utilisé dans « !tts saumon: ... »)"))
        self.language = QComboBox()
        for code, label in LANGUAGES.items():
            self.language.addItem(f"{tr(label)} ({code})", code)
        self.language.setCurrentIndex(max(0, self.language.findData(
            i18n.SPEECH_LANGUAGE_FOR_UI.get(i18n.current_language(), "fr"))))
        speech_note = QLabel(tr(
            "Le modèle sait parler ces 23 langues. Il ne parle pas le bengali, l'indonésien "
            "ni l'ourdou (le malais est très proche de l'indonésien, le hindi de l'ourdou parlé)."
        ))
        speech_note.setWordWrap(True)
        speech_note.setStyleSheet("color:#666")
        self.engine = QComboBox()
        for code in ENGINES:  # le premier est le choix par défaut
            self.engine.addItem(tr(ENGINE_LABELS[code]), code)
        self.engine.setToolTip(tr(ENGINE_HELP))
        engine_note = QLabel(tr(ENGINE_HELP))
        engine_note.setWordWrap(True)
        engine_note.setStyleSheet("color:#666")
        self.file_list = QListWidget()
        self.file_list.setMinimumHeight(90)
        add_btn = QPushButton(tr("Ajouter des fichiers audio ou vidéo..."))
        add_btn.clicked.connect(self._add_files)
        clear_btn = QPushButton(tr("Vider"))
        clear_btn.clicked.connect(self._clear_files)
        self.consent = QCheckBox(tr(
            "Je confirme que la personne dont c'est la voix a donné son accord\n"
            "pour être clonée et utilisée en TTS sur mon stream."
        ))
        self.clean = clean_checkbox()
        warn = QLabel(tr(CONSENT_TEXT))
        warn.setWordWrap(True)
        warn.setStyleSheet("color:#b35c00")
        tips = QLabel(tr(
            "Conseil : 15 à 60 s de parole claire, sans musique ni bruit de fond, "
            "une seule personne. Plusieurs extraits améliorent la ressemblance."
        ))
        tips.setWordWrap(True)

        btn_row = QHBoxLayout()
        btn_row.addWidget(add_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch()

        form = QFormLayout()
        form.addRow(tr("Nom"), self.name)
        form.addRow(tr("Langue parlée"), self.language)
        form.addRow("", speech_note)
        form.addRow(tr("Moteur"), self.engine)
        form.addRow("", engine_note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("Créer la voix"))
        buttons.button(QDialogButtonBox.Cancel).setText(tr("Annuler"))
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel(tr(
            "Extraits audio ou vidéo (mp3, wav, flac, ogg, opus, m4a, aac, wma, mp4, mkv, "
            "webm...). Tu peux aussi glisser-déposer les fichiers ici."
        )))
        lay.addWidget(self.file_list)
        lay.addLayout(btn_row)
        lay.addWidget(tips)
        lay.addWidget(self.clean)
        lay.addWidget(warn)
        lay.addWidget(self.consent)
        lay.addWidget(buttons)

        self.setAcceptDrops(True)

    def _add_files(self):
        audio = " ".join(f"*.{e}" for e in AUDIO_EXTENSIONS)
        video = " ".join(f"*.{e}" for e in VIDEO_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(
            self, tr("Extraits audio ou vidéo"), "",
            f"{tr('Audio et vidéo')} ({audio} {video});;Audio ({audio});;{tr('Vidéo')} ({video});;"
            f"{tr('Tous les fichiers')} (*)",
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
            QMessageBox.warning(self, tr("Nom manquant"), tr("Donne un nom à la voix."))
        elif not self.files:
            QMessageBox.warning(self, tr("Audio manquant"), tr("Ajoute au moins un fichier audio."))
        elif not self.consent.isChecked():
            QMessageBox.warning(self, tr("Accord requis"), tr(CONSENT_TEXT))
        else:
            self.accept()


# ----------------------------------------------------------------------------- main window
UNREADABLE_ROLE = Qt.UserRole + 1  # dossier d'une voix à la fiche illisible, dans la liste des voix

COMPUTE_CHOICES = (
    ("Automatique (meilleur GPU disponible)", "auto"),
    ("GPU NVIDIA ou AMD (CUDA / ROCm)", "cuda"),
    ("GPU Intel Arc (XPU)", "xpu"),
    ("GPU Apple Silicon (Metal)", "mps"),
    ("Processeur (lent)", "cpu"),
)


class EmotionSamplesDialog(QDialog):
    """Ajoute ou retire l'extrait où une voix joue une émotion (colère, peur...)."""

    def __init__(self, parent, voice):
        super().__init__(parent)
        self.voice = voice
        self.setWindowTitle(tr("Émotions de « {name} »", name=voice.name))
        self.choice: tuple[str, str, list[str]] | None = None  # (action, émotion, fichiers)
        self.style_combo = QComboBox()
        done = set(voice.styles_with_samples())
        for st in styles.STYLES.values():
            if st.emotion:
                mark = "  ✓ " + tr("extrait ajouté") if st.key in done else ""
                self.style_combo.addItem(f"({st.key}) {tr(st.label)}{mark}", st.key)
        info = QLabel(tr(
            "Pour qu'une émotion sonne vraiment naturelle, ajoute un extrait de 6 à 15 s "
            "où cette même voix la joue (crier de colère, chuchoter, trembler de peur...). "
            "Le modèle jouera l'émotion comme dans cet extrait, avec le timbre de la voix. "
            "Sans extrait, il joue l'émotion à sa façon."
        ))
        info.setWordWrap(True)
        add_btn = QPushButton("🎭 " + tr("Ajouter / remplacer l'extrait..."))
        add_btn.clicked.connect(self._add)
        self.clean = clean_checkbox()
        rm_btn = QPushButton(tr("Retirer l'extrait"))
        rm_btn.clicked.connect(self._remove)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.button(QDialogButtonBox.Close).setText(tr("Fermer"))
        close.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(info)
        lay.addWidget(self.style_combo)
        lay.addWidget(self.clean)
        row = QHBoxLayout()
        row.addWidget(add_btn)
        row.addWidget(rm_btn)
        lay.addLayout(row)
        lay.addWidget(close)

    def _add(self):
        exts = " ".join(f"*.{e}" for e in AUDIO_EXTENSIONS + VIDEO_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(
            self, tr("Extrait de l'émotion"), "", f"{tr('Audio ou vidéo')} ({exts})"
        )
        if files:
            self.choice = ("add", self.style_combo.currentData(), files)
            self.accept()

    def _remove(self):
        self.choice = ("remove", self.style_combo.currentData(), [])
        self.accept()


class ManualDialog(QDialog):
    """Manuel des commandes à copier dans le bot du streamer."""

    def __init__(self, parent, text: str):
        super().__init__(parent)
        self.setWindowTitle(tr("Manuel des commandes"))
        self.resize(560, 300)
        info = QLabel(tr(
            "Copie ce texte et colle-le dans ton bot (Nightbot, StreamElements...) comme réponse "
            "à une commande, par exemple {command}. Tu peux le modifier ici avant de le copier.",
            command="!ttshelp",
        ))
        info.setWordWrap(True)
        self.edit = QPlainTextEdit(text)
        self.count = QLabel()
        self.edit.textChanged.connect(self._update_count)
        copy_btn = QPushButton(tr("📋 Copier"))
        copy_btn.clicked.connect(self.copy)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(self.count)
        row.addStretch()
        row.addWidget(copy_btn)
        row.addWidget(buttons)
        lay = QVBoxLayout(self)
        lay.addWidget(info)
        lay.addWidget(self.edit, 1)
        lay.addLayout(row)
        self._update_count()

    def _update_count(self):
        n = len(self.edit.toPlainText())
        self.count.setText(tr("{count} / {max} caractères", count=n, max=MAX_CHARS))
        self.count.setStyleSheet("color:#c62828; font-weight:bold" if n > MAX_CHARS else "")

    def copy(self):
        QApplication.clipboard().setText(self.edit.toPlainText())
        self.count.setText(tr("Copié !") + "  " + self.count.text())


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
            tr("Modèle : le GPU a échoué, passage sur {device}", device=label)
            if self.engine.device == "cpu" else tr("Modèle : prêt sur {device}", device=label)
        )
        signal = self.bridge.download  # pas `self` : la fenêtre ne doit pas être retenue par ce module
        download.on_progress = lambda percent, total: signal.emit(
            -1 if percent is None else percent, f"{total / download.GB:.1f}")
        self._model_status = ""  # dernier état annoncé, à remettre après un téléchargement
        self.queue = SpeechQueue(self.engine, self.library, lambda: self.config, self.bridge.event.emit)
        self.processor = CommandProcessor(lambda: self.config, self.library.names, self._voice_language)
        self.chats: dict = {}  # plateforme -> client de chat connecté (plusieurs à la fois)
        self.cleaner = cleanup.Cleaner(self.config["model"].get("device", "auto"))
        # Cycle de vie des voix (fichiers, caches, moteurs, nettoyage) : ici, seulement l'affichage.
        self.voices = VoiceService(self.library, self.engine, self.cleaner)

        handler = QtLogHandler(self.bridge)
        logging.getLogger().addHandler(handler)

        tabs = QTabWidget()
        tabs.addTab(self._build_twitch_tab(), tr("Chat"))
        tabs.addTab(self._build_voices_tab(), tr("Voix"))
        tabs.addTab(self._build_test_tab(), tr("Tester"))
        tabs.addTab(self._build_settings_tab(), tr("Paramètres"))
        tabs.addTab(self._build_log_tab(), tr("Journal"))
        self.setCentralWidget(tabs)

        self.model_label = QLabel(tr("Modèle : non chargé"))
        self.statusBar().addPermanentWidget(self.model_label)

        self.update_btn = QPushButton()
        self.update_btn.setFlat(True)
        self.update_btn.setStyleSheet("color:#1a7f37; font-weight:bold")
        self.update_btn.clicked.connect(self._offer_update)
        self.update_btn.hide()
        self.statusBar().addPermanentWidget(self.update_btn)
        self._update_info: updater.ReleaseInfo | None = None
        self._update_busy = False

        file_menu = self.menuBar().addMenu(tr("Fichier"))
        update_action = QAction(tr("Rechercher une mise à jour..."), self)
        update_action.triggered.connect(lambda: self.check_update_async(manual=True))
        file_menu.addAction(update_action)
        repair_action = QAction(tr("Réparer l'installation") + "...", self)
        repair_action.triggered.connect(self.repair)
        file_menu.addAction(repair_action)
        file_menu.addSeparator()
        quit_action = QAction(tr("Quitter"), self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        self.bridge.event.connect(self._on_event)
        self.bridge.log_line.connect(self.log_view.appendPlainText)
        self.bridge.chat_status.connect(self._on_chat_status)
        self.bridge.model_status.connect(self._on_model_status)
        self.bridge.download.connect(self._on_download)
        self.bridge.voice_created.connect(self._on_voice_created)
        self.bridge.engine_changed.connect(self._on_engine_changed)
        self.bridge.update_checked.connect(self._on_update_checked)
        self.bridge.update_progress.connect(self._on_update_progress)
        self.bridge.update_done.connect(self._on_update_done)
        self.bridge.style_saved.connect(self._on_style_saved)

        self.bridge.voice_cleaned.connect(self._on_voice_cleaned)
        self.bridge.cleaning.connect(self._on_cleaning)
        self.bridge.mp3_exported.connect(self._on_mp3_exported)

        self._refresh_voices()
        # Déjà utilisé (ancienne licence acceptée, modèle déjà là) : chargement d'office.
        # Après une mise à jour, le nouveau modèle se télécharge alors tout seul.
        self.engine.classic_allowed = bool(self.config["model"].get("license_accepted"))
        if any(v.is_classic for v in self.library.list()) and not self.engine.classic_allowed:
            self.ensure_license(ENGINE_CLASSIC)  # voix classiques (créées avant la 0.3)
        if (self.config["model"].get("license_accepted") or engine_mod.MODEL_DIR.exists()
                or engine_mod.OLD_MODEL_DIR.exists() or classic_mod.MODEL_DIR.exists()
                or light_mod.MODEL_DIR.exists()):
            self.load_model_async()
        self.clean_old_voices_async()
        if self.config["chat"].get("auto_connect"):
            self.connect_filled_platforms()
        if (self.config["updates"].get("check_on_start", True)
                and not os.environ.get("SAUMON_TTS_NO_UPDATE_CHECK")
                and not updater.is_dev_checkout()):
            self.check_update_async(manual=False)

    # ---------------------------------------------------------------- tabs
    def _build_twitch_tab(self) -> QWidget:
        w = QWidget()
        hints = {
            "twitch": tr("nom de ta chaîne Twitch"),
            "kick": tr("nom de ta chaîne Kick"),
            "youtube": tr("@ta_chaîne YouTube ou lien du live"),
            "tiktok": tr("@ton_pseudo TikTok"),
        }
        self.channel_edits: dict[str, QLineEdit] = {}
        self.chat_status_labels: dict[str, QLabel] = {}
        self.chat_dots: dict[str, QLabel] = {}
        self.chat_buttons: dict[str, QPushButton] = {}
        self.chat_states: dict[str, str] = {}
        dot_font = QFont()
        dot_font.setPointSize(16)
        grid = QGridLayout()
        for row, (platform, (label, _cls)) in enumerate(PLATFORMS.items()):
            dot = QLabel("●")
            dot.setFont(dot_font)
            edit = QLineEdit(self.config[platform].get("channel", ""))
            edit.setPlaceholderText(hints[platform])
            edit.setLayoutDirection(Qt.LeftToRight)
            edit.editingFinished.connect(self._save_twitch_fields)
            edit.textChanged.connect(lambda _t, p=platform: self._refresh_chat_row(p))
            btn = QPushButton()
            btn.setMinimumWidth(110)
            btn.clicked.connect(lambda _c=False, p=platform: self.toggle_platform(p))
            status = QLabel("")
            status.setMinimumWidth(220)
            name = QLabel(label)
            bold = QFont()
            bold.setBold(True)
            name.setFont(bold)
            self.channel_edits[platform] = edit
            self.chat_status_labels[platform] = status
            self.chat_dots[platform] = dot
            self.chat_buttons[platform] = btn
            grid.addWidget(dot, row, 0)
            grid.addWidget(name, row, 1)
            grid.addWidget(edit, row, 2)
            grid.addWidget(btn, row, 3)
            grid.addWidget(status, row, 4)
        grid.setColumnStretch(2, 1)
        insta = QLabel(tr("Instagram : impossible pour l'instant, Instagram ne laisse pas les "
                          "applis lire le chat d'un live."))
        insta.setStyleSheet("color: gray")
        insta.setWordWrap(True)
        grid.addWidget(insta, len(PLATFORMS), 0, 1, 5)
        legend = QLabel("   ".join(
            f'<span style="color:{STATE_COLORS[state]}; font-size:14pt">●</span> {text}'
            for state, text in (
                (CONNECTED, tr("connecté")),
                (CONNECTING, tr("connexion en cours / en attente du live")),
                (DISCONNECTED, tr("déconnecté")),
                (EMPTY, tr("chaîne non remplie")),
            )))
        legend.setTextFormat(Qt.RichText)
        legend.setWordWrap(True)
        grid.addWidget(legend, len(PLATFORMS) + 1, 0, 1, 5)
        self.channel_edit = self.channel_edits["twitch"]
        self.connect_btn = QPushButton(tr("Tout connecter"))
        self.connect_btn.clicked.connect(self.toggle_chat)
        self.chat_status_label = QLabel(tr(
            "Remplis une ou plusieurs plateformes pour un multi-live (laisse vides celles que tu "
            "n'utilises pas). Tous les messages passent dans la même file, lus un par un. "
            "TikTok et YouTube passent par un accès non officiel qui peut casser si la "
            "plateforme change."))
        self.chat_status_label.setWordWrap(True)
        self.chat_status_label.setStyleSheet("color: gray")
        self.auto_connect = QCheckBox(tr("Se connecter au démarrage"))
        self.auto_connect.setChecked(bool(self.config["chat"].get("auto_connect")))
        self.auto_connect.toggled.connect(self._save_twitch_fields)

        top = QHBoxLayout()
        top.addLayout(grid, 1)
        top.addWidget(self.connect_btn, 0, Qt.AlignTop)

        self.now_label = QLabel("—")
        self.now_label.setWordWrap(True)
        f = QFont()
        f.setPointSize(11)
        self.now_label.setFont(f)
        self.queue_label = QLabel(tr("En attente : {count}", count=0))

        skip_btn = QPushButton("⏭ " + tr("Passer"))
        skip_btn.clicked.connect(self.queue.skip)
        clear_btn = QPushButton("🗑 " + tr("Vider la file"))
        clear_btn.clicked.connect(self.queue.clear)
        self.pause_btn = QPushButton("⏸ " + tr("Pause"))
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._toggle_pause)
        self.enabled_box = QCheckBox(tr("TTS activé"))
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
        manual_btn = QPushButton(tr("📋 Manuel des commandes pour ton bot..."))
        manual_btn.setToolTip(tr("Un résumé des commandes de 500 caractères maximum, à copier"))
        manual_btn.clicked.connect(self.show_manual)
        manual_row = QHBoxLayout()
        manual_row.addWidget(manual_btn)
        manual_row.addStretch()
        lay.addLayout(manual_row)
        box = QGroupBox(tr("Lecture en cours"))
        bl = QVBoxLayout(box)
        bl.addWidget(self.now_label)
        lay.addWidget(box)
        lay.addLayout(ctl)
        lay.addWidget(self.events_view, 1)
        for platform in PLATFORMS:
            self._refresh_chat_row(platform)
        return w

    def _build_voices_tab(self) -> QWidget:
        w = QWidget()
        self.voice_table = QTableWidget(0, 5)
        self.voice_table.setHorizontalHeaderLabels(
            [tr("Nom"), tr("Langue"), tr("Moteur"), tr("Durée des extraits"), tr("Émotions")]
        )
        self.voice_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.voice_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.voice_table.setEditTriggers(QTableWidget.NoEditTriggers)

        new_btn = QPushButton("➕ " + tr("Nouvelle voix depuis des mp3..."))
        new_btn.clicked.connect(self.new_voice)
        del_btn = QPushButton(tr("Supprimer"))
        del_btn.clicked.connect(self.delete_voice)
        default_btn = QPushButton(tr("Définir par défaut"))
        default_btn.clicked.connect(self.set_default_voice)
        emotion_btn = QPushButton("🎭 " + tr("Émotions..."))
        emotion_btn.setToolTip(tr("Ajouter un extrait où la voix est énervée, a peur, chuchote..."))
        emotion_btn.clicked.connect(self.edit_emotions)
        self.clean_btn = QPushButton("🧹 " + tr("Nettoyer les extraits"))
        self.clean_btn.setToolTip(tr(CLEAN_HELP))
        self.clean_btn.clicked.connect(self.clean_selected_voice)
        self.restore_btn = QPushButton("↩ " + tr("Remettre les originaux"))
        self.restore_btn.clicked.connect(self.restore_selected_voice)
        self.voice_table.itemSelectionChanged.connect(self._refresh_clean_buttons)
        self.voice_busy = QLabel("")
        self.voice_busy.setWordWrap(True)

        row = QHBoxLayout()
        for b in (new_btn, emotion_btn, default_btn, del_btn):
            row.addWidget(b)
        row.addStretch()
        clean_row = QHBoxLayout()
        for b in (self.clean_btn, self.restore_btn):
            clean_row.addWidget(b)
        clean_row.addWidget(self.voice_busy, 1)

        warn = QLabel(tr(CONSENT_TEXT))
        warn.setWordWrap(True)
        warn.setStyleSheet("color:#b35c00")

        lay = QVBoxLayout(w)
        lay.addWidget(warn)
        lay.addLayout(row)
        lay.addLayout(clean_row)
        lay.addWidget(self.voice_table, 1)
        note = QLabel(tr(ENGINE_HELP) + "\n" + tr(CLEAN_NOTE))
        note.setWordWrap(True)
        lay.addWidget(note)
        return w

    def _build_test_tab(self) -> QWidget:
        w = QWidget()
        self.test_voice = QComboBox()
        self.test_text = QPlainTextEdit(tr("Salut le chat ! Ceci est un test de Saumon TTS."))
        self.test_text.setPlaceholderText(tr("Tu peux commencer par une variation, ex. (angry) ou (asmr)"))
        play = QPushButton("▶ " + tr("Lire"))
        play.clicked.connect(self.test_speak)
        self.export_btn = QPushButton("💾 " + tr("Exporter en MP3") + "...")
        self.export_btn.setToolTip(tr("Enregistre ce texte, lu par cette voix, dans un fichier MP3"))
        self.export_btn.clicked.connect(self.export_mp3)
        self._export_dir = ""  # dossier du dernier export
        buttons = QHBoxLayout()
        buttons.addWidget(play, 1)
        buttons.addWidget(self.export_btn, 1)
        sim = QLineEdit()
        sim.setPlaceholderText(tr("Simuler un message du chat, ex. !tts saumon: bonjour"))
        sim.returnPressed.connect(lambda: self._simulate_chat(sim.text()))
        lay = QVBoxLayout(w)
        form = QFormLayout()
        form.addRow(tr("Voix"), self.test_voice)
        lay.addLayout(form)
        lay.addWidget(self.test_text, 1)
        lay.addLayout(buttons)
        lay.addWidget(QLabel(tr("Simulation du chat (comme si tu écrivais en tant que streamer) :")))
        lay.addWidget(sim)
        return w

    def _build_settings_tab(self) -> QWidget:
        w = QWidget()
        t, a, m = self.config["tts"], self.config["audio"], self.config["model"]
        self.s_command = QLineEdit(t["command"])
        self.s_skip = QLineEdit(t.get("skip_command", ""))
        self.s_default_voice = QComboBox()
        self.s_allow_choice = QCheckBox(tr("Les viewers peuvent choisir la voix (« !tts voix: texte »)"))
        self.s_allow_choice.setChecked(t.get("allow_voice_choice", True))
        self.s_allow_styles = QCheckBox(tr("Variations de voix (« !tts (angry) texte », (asmr), (robot)...)"))
        self.s_allow_styles.setChecked(t.get("allow_styles", True))
        self.s_permission = QComboBox()
        for key, label in PERMISSION_LEVELS.items():
            self.s_permission.addItem(tr(label), key)
        self.s_permission.setCurrentIndex(list(PERMISSION_LEVELS).index(t.get("permission", "everyone")))
        self.s_max_chars = QSpinBox(maximum=1000)
        self.s_max_chars.setValue(int(t.get("max_chars", 200)))
        self.s_cooldown = QSpinBox(maximum=3600, suffix=" s")
        self.s_cooldown.setValue(int(t.get("user_cooldown_s", 15)))
        self.s_max_queue = QSpinBox(maximum=200)
        self.s_max_queue.setValue(int(t.get("max_queue", 10)))
        self.s_read_user = QCheckBox(tr("Lire le pseudo avant le message"))
        self.s_read_user.setChecked(t.get("read_username", False))
        self.s_strip_emotes = QCheckBox(tr("Ignorer les emotes"))
        self.s_strip_emotes.setChecked(t.get("strip_emotes", True))
        self.s_strip_links = QCheckBox(tr("Ignorer les liens"))
        self.s_strip_links.setChecked(t.get("strip_links", True))
        self.s_ignored = QLineEdit(", ".join(t.get("ignored_users", [])))
        self.s_banned = QLineEdit(", ".join(t.get("banned_words", [])))
        # Commandes et pseudos s'écrivent de gauche à droite, même en arabe ou en ourdou.
        for edit in (self.s_command, self.s_skip, self.s_ignored):
            edit.setLayoutDirection(Qt.LeftToRight)
            edit.setAlignment(Qt.AlignLeft)

        self.s_device = QComboBox()
        self._fill_outputs(a.get("output_device"), convert=True)
        refresh_btn = QPushButton(tr("Actualiser"))
        refresh_btn.setToolTip(tr("Relit la liste après avoir branché ou débranché un appareil"))
        refresh_btn.clicked.connect(self.refresh_outputs)
        device_row = QHBoxLayout()
        device_row.addWidget(self.s_device, 1)
        device_row.addWidget(refresh_btn)
        self.s_keep_open = QCheckBox(tr("Garder la sortie audio ouverte entre les messages"))
        self.s_keep_open.setChecked(bool(a.get("keep_open", False)))
        self.s_keep_open.setToolTip(tr("Évite que le début de la voix soit coupé quand la carte son met du temps à se réveiller. La sortie reste réservée par Saumon-TTS tant que l'appli est ouverte."))
        self.s_volume = QSpinBox(maximum=150, suffix=" %")
        self.s_volume.setValue(int(round(float(a.get("volume", 0.9)) * 100)))
        self.s_speed = QDoubleSpinBox(minimum=0.5, maximum=2.0, singleStep=0.1)
        self.s_speed.setValue(float(a.get("speed", 1.0)))
        self.s_temp = QDoubleSpinBox(minimum=0.1, maximum=1.5, singleStep=0.05)
        self.s_temp.setValue(float(a.get("temperature", 0.8)))
        self.s_compute = QComboBox()
        for label, key in COMPUTE_CHOICES:
            self.s_compute.addItem(tr(label), key)
        self.s_compute.setCurrentIndex(max(0, self.s_compute.findData(m.get("device", "auto"))))

        g1 = QGroupBox(tr("Commande du chat"))
        f1 = QFormLayout(g1)
        f1.addRow(tr("Commande TTS"), self.s_command)
        f1.addRow(tr("Commande pour passer (modos)"), self.s_skip)
        f1.addRow(tr("Voix par défaut"), self.s_default_voice)
        f1.addRow("", self.s_allow_choice)
        f1.addRow("", self.s_allow_styles)
        f1.addRow(tr("Qui peut l'utiliser"), self.s_permission)
        f1.addRow(tr("Longueur max. (caractères)"), self.s_max_chars)
        f1.addRow(tr("Délai par viewer"), self.s_cooldown)
        f1.addRow(tr("Taille max. de la file"), self.s_max_queue)
        f1.addRow("", self.s_read_user)
        f1.addRow("", self.s_strip_emotes)
        f1.addRow("", self.s_strip_links)
        f1.addRow(tr("Utilisateurs ignorés"), self.s_ignored)
        self.s_banned.setToolTip(tr("Mots entiers, séparés par des virgules. Accents, ponctuation et chiffres à la place "
                                    "des lettres sont reconnus. Ajoute * pour le début d'un mot : « idiot* »."))
        f1.addRow(tr("Mots interdits"), self.s_banned)

        g0 = QGroupBox(tr("Langue de l'interface"))
        f0 = QFormLayout(g0)
        self.s_language = QComboBox()
        self.s_language.addItem(tr("Automatique (langue du système)"), "auto")
        for code, label in i18n.UI_LANGUAGES.items():
            self.s_language.addItem(label, code)
        self.s_language.setCurrentIndex(
            max(0, self.s_language.findData(self.config["ui"].get("language", "auto")))
        )
        f0.addRow("🌐", self.s_language)

        g2 = QGroupBox(tr("Audio et modèle"))
        f2 = QFormLayout(g2)
        f2.addRow(tr("Sortie audio"), device_row)
        f2.addRow("", self.s_keep_open)
        f2.addRow(tr("Volume"), self.s_volume)
        f2.addRow(tr("Vitesse"), self.s_speed)
        f2.addRow(tr("Expressivité (température, moteur classique)"), self.s_temp)
        f2.addRow(tr("Calcul"), self.s_compute)

        g3 = QGroupBox(tr("Mise à jour"))
        v3 = QVBoxLayout(g3)
        self.version_label = QLabel(tr("Version installée : {version}", version=__version__))
        self.s_check_updates = QCheckBox(tr("Vérifier au démarrage s'il existe une nouvelle version"))
        self.s_check_updates.setChecked(self.config["updates"].get("check_on_start", True))
        self.check_update_btn = QPushButton("🔄 " + tr("Rechercher une mise à jour"))
        self.check_update_btn.clicked.connect(lambda: self.check_update_async(manual=True))
        v3.addWidget(self.version_label)
        v3.addWidget(self.s_check_updates)
        v3.addWidget(self.check_update_btn)
        repair_btn = QPushButton("🔧 " + tr("Réparer l'installation") + "...")
        repair_btn.clicked.connect(self.repair)
        v3.addWidget(repair_btn)
        v3.addWidget(QLabel(tr("Tes réglages, tes voix et le modèle sont conservés.")))

        g4 = QGroupBox(tr("Sauvegarde"))
        v4 = QVBoxLayout(g4)
        backup_label = QLabel(tr("Tes réglages, tes voix et tes sons sont tous dans le dossier config. Copie-le pour tout sauvegarder, remets-le pour tout retrouver."))
        backup_label.setWordWrap(True)
        open_config_btn = QPushButton("📂 " + tr("Ouvrir le dossier config"))
        open_config_btn.clicked.connect(self.open_config_dir)
        v4.addWidget(backup_label)
        v4.addWidget(open_config_btn)

        save = QPushButton("💾 " + tr("Enregistrer"))
        save.clicked.connect(self.save_settings)

        cols = QHBoxLayout()
        cols.addWidget(g1, 3)
        right = QVBoxLayout()
        right.addWidget(g0)
        right.addWidget(g2)
        right.addWidget(g3)
        right.addWidget(g4)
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
    def ensure_license(self, engine: str = ENGINE_CLASSIC) -> bool:
        """Le moteur expressif est sous licence libre (Apache 2.0) ; le classique (XTTS-v2) demande d'accepter
        sa licence non commerciale une fois. Refusée : ses voix passent par le moteur expressif."""
        if engine != ENGINE_CLASSIC or self.config["model"].get("license_accepted"):
            return True
        box = QMessageBox(self)
        box.setWindowTitle(tr("Licence du modèle XTTS-v2"))
        box.setTextFormat(Qt.RichText)
        box.setText(tr(
            "Saumon-TTS utilise le modèle <b>XTTS-v2</b> de Coqui (environ 1,8 Go, "
            "téléchargé une seule fois).<br><br>Ce modèle est distribué sous la "
            "<a href='{url}'>Coqui Public Model License</a>, qui autorise "
            "uniquement un usage <b>non commercial</b>.<br><br>Acceptes-tu cette licence ?",
            url=classic_mod.LICENSE_URL,
        ))
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        if box.exec() != QMessageBox.Yes:
            return False
        self.config["model"]["license_accepted"] = True
        save_config(self.config)
        self.engine.classic_allowed = True
        return True

    def _engines_in_use(self) -> list[str]:
        """Moteurs à charger au lancement : ceux des voix (léger s'il n'y a aucune voix)."""
        return self.voices.engines_in_use()

    @property
    def _model_loading(self) -> bool:
        return self.voices.loading

    def _on_model_status(self, text: str):
        self._model_status = text
        self.model_label.setText(text)

    def _on_download(self, percent: int, size: str):
        if percent >= 0:
            self.model_label.setText(tr("Modèle : téléchargement, {percent} % de {size} Go",
                                        percent=percent, size=size))
        elif self._model_status:
            self.model_label.setText(self._model_status)

    def load_model_async(self):
        engines = self.voices.engines_to_load()
        if not engines or not self.voices.begin_loading():
            return
        self.bridge.model_status.emit(tr("Modèle : chargement..."))

        def work():
            try:
                t0 = time.time()
                self.voices.load_engines(engines)
                self.bridge.model_status.emit(
                    tr("Modèle : prêt sur {device} ({seconds} s)",
                       device=self.engine.device_label, seconds=f"{time.time() - t0:.0f}")
                )
            except Exception as exc:
                log.exception("Chargement du modèle impossible")
                self.bridge.model_status.emit(tr("Modèle : erreur ({error})", error=explain(exc)))

        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------------- voices
    def _release_unused_engines(self):
        """Après la suppression d'une voix ou un changement de moteur : rend la mémoire inutile."""
        used = self._engines_in_use()
        if self._model_loading or any(self.engine.is_loaded(e) for e in self.engine.backends if e not in used):
            # à part : une phrase ou un chargement en cours garde le moteur occupé
            threading.Thread(target=self.engine.release_unused, args=(self._engines_in_use,), daemon=True).start()

    def _refresh_voices(self):
        self._release_unused_engines()
        voices = self.library.list()
        default = self.config["tts"].get("default_voice", "")
        self.voice_table.setRowCount(len(voices))
        for r, v in enumerate(voices):
            name = v.name + ("  ★ " + tr("(par défaut)") if v.name == default else "")
            self.voice_table.setItem(r, 0, QTableWidgetItem(name))
            self.voice_table.setItem(r, 1, QTableWidgetItem(tr(LANGUAGES.get(v.language, v.language))))
            combo = self.voice_table.cellWidget(r, 2)
            if combo is None:
                combo = EngineCombo()
                # « activated » : seulement un choix de l'utilisateur, pas cette mise à jour.
                combo.activated.connect(lambda _i, c=combo: self._engine_chosen(c))
                self.voice_table.setCellWidget(r, 2, combo)
            combo.voice = v.name
            combo.setCurrentIndex(combo.findData(v.engine))
            self.voice_table.setItem(r, 3, QTableWidgetItem(tr(
                "{seconds} s, {count} fichier(s)", seconds=f"{v.duration:.0f}", count=len(v.samples)
            )))
            emo = ", ".join(f"({k})" for k in v.styles_with_samples()) or "—"
            self.voice_table.setItem(r, 4, QTableWidgetItem(emo))
            self.voice_table.item(r, 0).setData(Qt.UserRole, v.name)
        for folder in self.library.unreadable():  # montrées quand même : leurs extraits existent encore
            r = self.voice_table.rowCount()
            self.voice_table.insertRow(r)
            for col, text in enumerate((f"⚠ {folder.name}", "—", "—", tr("fiche illisible"), "—")):
                item = QTableWidgetItem(text)
                item.setToolTip(self._unreadable_help(folder))
                self.voice_table.setItem(r, col, item)
            self.voice_table.item(r, 0).setData(UNREADABLE_ROLE, str(folder))
        names = [v.name for v in voices]
        # Onglet Tester : la voix par défaut au démarrage (liste encore vide), puis le choix de l'utilisateur.
        tested = self.test_voice.currentText()
        if tested not in names:
            tested = default
        for combo, current in ((self.test_voice, tested), (self.s_default_voice, default)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if current in names:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        self._refresh_clean_buttons()
        self._update_syntax_help()

    @staticmethod
    def _unreadable_help(folder: Path) -> str:
        return tr("La fiche de la voix « {name} » est abîmée, mais ses extraits sont toujours là : {path}. "
                  "Crée une nouvelle voix avec ces fichiers, puis supprime l'ancienne.",
                  name=folder.name, path=folder)

    def show_startup_notices(self):
        """Ce qui a été réparé ou n'a pas pu être lu au lancement, en une seule fenêtre."""
        texts = []
        for kind, names, kept in config_mod.NOTICES:
            if kind == "unreadable":
                text = tr("Le fichier de réglages (config.json) était illisible : les réglages par défaut "
                          "sont utilisés.")
            else:
                text = tr("Des réglages invalides ont été remis à leur valeur par défaut : {names}.",
                          names=", ".join(names))
            if kept:
                text += " " + tr("L'ancien fichier est gardé dans le dossier config : {file}", file=kept)
            texts.append(text)
        config_mod.NOTICES.clear()
        texts += [self._unreadable_help(folder) for folder in self.library.unreadable()]
        if texts:
            QMessageBox.warning(self, "Saumon-TTS", "\n\n".join(texts))
        if sys.platform == "win32" and not updater.is_dev_checkout(updater.APP_ROOT):
            windows_install.remove_runtime(updater.APP_ROOT)
            self._replace_old_scripts()
        if pending.install_pending(updater.APP_ROOT) or (
                sys.platform == "win32" and windows_install.outdated(updater.APP_ROOT)):
            self._ask_install(tr("L'installation de la version {version} n'est pas terminée.", version=__version__))

    def _replace_old_scripts(self):
        """Première ouverture après une version ≤ 0.4.0 : les .bat laissent la place au raccourci."""
        try:
            if not windows_install.remove_old_scripts(updater.APP_ROOT):
                return
            log.info("Anciens fichiers .bat retirés")
            ask = QMessageBox.question(
                self, "Saumon-TTS",
                tr("Les fichiers .bat ont disparu : ouvre maintenant Saumon-TTS avec le raccourci « Saumon-TTS », "
                   "dans le dossier de l'application. En mettre un aussi sur le Bureau ?"),
            )
            if ask == QMessageBox.Yes:
                desktop = QStandardPaths.writableLocation(QStandardPaths.DesktopLocation)
                shutil.copy(updater.APP_ROOT / windows_install.SHORTCUT, desktop)
        except OSError:
            log.exception("Raccourcis impossibles à créer")

    def repair(self):
        self._ask_install(tr("La réparation réinstalle les composants manquants ou abîmés. Tes réglages et tes voix "
                             "sont conservés."), tr("Réparer l'installation"))

    def _voice_language(self, name: str) -> str:
        voice = self.library.get(name)
        return voice.language if voice else "fr"

    def _selected_voice(self) -> str | None:
        row = self.voice_table.currentRow()
        if row < 0:
            return None
        return self.voice_table.item(row, 0).data(Qt.UserRole)

    def new_voice(self):
        dlg = NewVoiceDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        name, files = dlg.name.text().strip(), list(dlg.files)
        language = dlg.language.currentData()
        engine = dlg.engine.currentData()
        clean = dlg.clean.isChecked()
        if not self.ensure_license(engine):
            engine = ENGINE_LIGHT
        self.voice_busy.setText(tr("Création de « {name} »...", name=name))

        def work():
            try:
                done = self.voices.create(name, files, language, engine, clean, **self._loading_status())
            except Exception as exc:
                log.exception("Création de voix impossible")
                self.bridge.voice_created.emit(name, explain(exc), "")
                return
            # Elle est bien là, même si son moteur n'a pas pu être préparé.
            self.bridge.voice_created.emit(done.voice.name, "", explain(done.not_ready) if done.not_ready else "")

        threading.Thread(target=work, daemon=True).start()

    def _loading_status(self) -> dict:
        """Annonces de chargement d'un moteur pendant la préparation d'une voix (fils de travail)."""
        emit = self.bridge.model_status.emit
        return {"on_loading": lambda engine: emit(tr("Modèle : chargement...")),
                "on_loaded": lambda engine: emit(tr("Modèle : prêt sur {device}", device=self.engine.device_label))}

    def _show_not_ready(self, title: str, error: str) -> None:
        self._on_model_status(tr("Modèle : erreur ({error})", error=error.splitlines()[-1]))
        QMessageBox.information(
            self, title, tr("Son moteur n'est pas encore prêt : {error}", error=error) + "\n\n"
            + tr("La voix est bien enregistrée. Elle se préparera toute seule à sa première phrase, une fois "
                 "le problème réglé."))

    def _on_voice_created(self, name: str, error: str, not_ready: str):
        self.voice_busy.setText("")
        if error:
            QMessageBox.warning(self, tr("Voix non créée"), error)
        else:
            if not self.config["tts"].get("default_voice"):
                self.config["tts"]["default_voice"] = name
                save_config(self.config)
            if not_ready:
                self._show_not_ready(tr("Voix « {name} » créée", name=name), not_ready)
            else:
                self.statusBar().showMessage(tr("Voix « {name} » prête", name=name), 5000)
        self._refresh_voices()

    def delete_voice(self):
        name = self._selected_voice()
        if not name:
            self._delete_unreadable()
            return
        if QMessageBox.question(
            self, tr("Supprimer"), tr("Supprimer la voix « {name} » ?", name=name)
        ) != QMessageBox.Yes:
            return
        self.remove_voice(name)

    def _delete_unreadable(self):
        item = self.voice_table.item(self.voice_table.currentRow(), 0)
        folder = item.data(UNREADABLE_ROLE) if item else None
        if not folder or QMessageBox.question(
            self, tr("Supprimer"),
            tr("Supprimer la voix « {name} » ?", name=Path(folder).name) + "\n\n"
            + tr("Ses extraits seront effacés aussi : {path}", path=folder),
        ) != QMessageBox.Yes:
            return
        if not remove_tree(Path(folder)):
            log.warning("Dossier de voix non supprimé : %s", folder)
        self._refresh_voices()

    def remove_voice(self, name: str) -> bool:
        """Supprime une voix sans rien laisser : fichiers, cache du modèle, réglages."""
        error = ""
        try:
            self.voices.delete(name)
        except OSError as exc:
            log.warning("Suppression de la voix « %s » : %s", name, exc)
            error = str(exc)
        if voice_key(self.config["tts"].get("default_voice", "")) == voice_key(name):
            self.config["tts"]["default_voice"] = ""
            save_config(self.config)
        self._refresh_voices()
        if error:
            QMessageBox.warning(self, tr("Supprimer"), error)
            return False
        log.info("Voix « %s » supprimée", name)
        return True

    def edit_emotions(self):
        name = self._selected_voice()
        voice = self.library.get(name) if name else None
        if voice is None:
            QMessageBox.information(self, tr("Émotions"), tr("Sélectionne d'abord une voix dans la liste."))
            return
        dlg = EmotionSamplesDialog(self, voice)
        if dlg.exec() != QDialog.Accepted or not dlg.choice:
            return
        action, style, files = dlg.choice
        self.save_style_samples(voice.name, style, files if action == "add" else [], dlg.clean.isChecked())

    def save_style_samples(self, name: str, style: str, files: list[str], clean: bool = False):
        """files vide = retire l'extrait. Le travail se fait dans un thread."""
        if self.library.get(name) is None:
            return
        if not files:
            self.voices.remove_emotion_samples(name, style)
            self.bridge.style_saved.emit(tr("Extrait ({style}) retiré de « {name} »", style=style, name=name), "")
            return
        self.voice_busy.setText(tr("Ajout de l'extrait ({style})...", style=style))

        def work():
            try:
                total = self.voices.set_emotion_samples(name, style, files, clean)
                self.bridge.style_saved.emit(tr(
                    "Extrait ({style}) ajouté à « {name} » ({seconds} s)",
                    style=style, name=name, seconds=f"{total:.0f}",
                ), "")
            except Exception as exc:
                log.exception("Ajout de l'extrait impossible")
                self.bridge.style_saved.emit("", explain(exc))

        threading.Thread(target=work, daemon=True).start()

    def _on_style_saved(self, message: str, error: str):
        self.voice_busy.setText("")
        if error:
            QMessageBox.warning(self, tr("Extrait non ajouté"), error)
        else:
            log.info(message)
            self.statusBar().showMessage(message, 6000)
        self._refresh_voices()

    # ---------------------------------------------------------------- nettoyage des extraits
    def _refresh_clean_buttons(self):
        name = self._selected_voice()
        voice = self.library.get(name) if name else None
        self.clean_btn.setEnabled(voice is not None)
        self.restore_btn.setEnabled(voice is not None and voice.has_originals())

    def clean_old_voices_async(self):
        """Voix créées avant la 0.3.2 : leurs extraits sont nettoyés une seule fois, en arrière-plan."""
        names = self.voices.to_clean()
        if names:
            log.info("Nettoyage automatique des extraits de %d voix : %s", len(names), ", ".join(names))
            self.clean_voices_async(names, manual=False)

    def clean_selected_voice(self):
        name = self._selected_voice()
        if name:
            self.clean_voices_async([name], manual=True)

    def clean_voices_async(self, names: list[str], manual: bool):
        self.bridge.cleaning.emit(tr("Nettoyage des extraits en attente..."))

        def on_voice(name, index, count):
            self.bridge.cleaning.emit(tr("Nettoyage des extraits de « {name} » ({index}/{count})...",
                                         name=name, index=index, count=count))

        def on_result(name, voice, error):
            if error is not None:
                self.bridge.voice_cleaned.emit("", explain(error), manual)
            elif voice is not None:  # sinon : supprimée pendant le nettoyage
                message = (tr("Extraits de « {name} » nettoyés", name=name) if voice.has_originals() else
                           tr("Extraits de « {name} » déjà propres : rien à retirer", name=name))
                self.bridge.voice_cleaned.emit(message, "", manual)

        def work():
            cleaned = self.voices.clean(names, on_voice, on_result)
            # Le séparateur a rendu sa mémoire : réanalyse des voix nettoyées.
            for voice in cleaned:
                self._prepare_cleaned(voice)
            self.bridge.cleaning.emit("")

        threading.Thread(target=work, name="voice-clean", daemon=True).start()

    def _prepare_cleaned(self, voice) -> None:
        self.voices.prepare_if_engine_ready(
            voice, on_start=lambda: self.bridge.cleaning.emit(tr("Préparation de « {name} »...", name=voice.name)),
            **self._loading_status())

    def restore_selected_voice(self):
        name = self._selected_voice()
        if not name:
            return
        self.bridge.cleaning.emit(tr("Préparation de « {name} »...", name=name))

        def work():
            try:
                voice = self.voices.restore(name)
                self.bridge.voice_cleaned.emit(tr("Extraits d'origine de « {name} » remis", name=name), "", True)
                self._prepare_cleaned(voice)
            except Exception as exc:
                log.exception("Retour aux extraits d'origine impossible")
                self.bridge.voice_cleaned.emit("", explain(exc), True)
            self.bridge.cleaning.emit("")

        threading.Thread(target=work, name="voice-restore", daemon=True).start()

    def _on_cleaning(self, text: str):
        self.voice_busy.setText(text)
        if text:
            self.statusBar().showMessage("🧹 " + text)
        elif self.statusBar().currentMessage().startswith("🧹"):
            self.statusBar().clearMessage()

    def _on_voice_cleaned(self, message: str, error: str, manual: bool):
        if error and manual:
            QMessageBox.warning(self, tr("Nettoyage impossible"), error)
        elif error:
            self.statusBar().showMessage(tr("Nettoyage impossible : {error}", error=error), 10000)
        else:
            log.info(message)
            self.statusBar().showMessage(message, 6000)
        self._refresh_voices()

    def _engine_chosen(self, combo: EngineCombo):
        voice = self.library.get(combo.voice)
        if voice is None or voice.engine == combo.currentData():
            return
        if not self.set_voice_engine(voice.name, combo.currentData()):
            self._refresh_voices()  # licence refusée : la liste revient à l'ancien moteur

    def set_voice_engine(self, name: str, engine: str) -> bool:
        if not self.ensure_license(engine):
            return False
        voice = self.voices.set_engine(name, engine)
        self._refresh_voices()
        message = tr("Moteur de « {name} » : {engine}", name=voice.name, engine=tr(ENGINE_SHORT[engine]))
        log.info(message)
        self.voice_busy.setText(tr("Préparation de « {name} »...", name=voice.name))

        def work():
            try:
                self.voices.prepare(voice, **self._loading_status())
                self.bridge.engine_changed.emit(message, "")
            except Exception as exc:
                log.exception("Changement de moteur")
                self.bridge.engine_changed.emit(message, explain(exc))

        threading.Thread(target=work, daemon=True).start()
        return True

    def _on_engine_changed(self, message: str, not_ready: str):
        self.voice_busy.setText("")
        if not_ready:
            self._show_not_ready(message, not_ready)
        else:
            self.statusBar().showMessage(message, 6000)
        self._refresh_voices()

    def set_default_voice(self):
        name = self._selected_voice()
        if name:
            self.config["tts"]["default_voice"] = name
            save_config(self.config)
            self._refresh_voices()

    # ---------------------------------------------------------------- test
    def _test_request(self) -> TTSRequest | None:
        """Le texte et la voix de l'onglet Tester, prêts à lire ; None s'il manque quelque chose."""
        voice = self.test_voice.currentText()
        text = self.test_text.toPlainText().strip()
        if not voice:
            QMessageBox.information(self, tr("Aucune voix"), tr("Crée d'abord une voix dans l'onglet Voix."))
            return None
        selected = self.library.get(voice)
        if not text or not self.ensure_license(selected.engine if selected else ENGINE_EXPRESSIVE):
            return None
        if not self.config["tts"].get("allow_styles", True):
            return TTSRequest("test", "Test", voice, styles.untag(text))
        resolve = None
        if self.config["tts"].get("allow_voice_choice", True):
            resolve = lambda n: (v.name if (v := self.library.get(n)) else None)  # noqa: E731
        text = " ".join(styles.normalize_inline(text, resolve).split())
        return TTSRequest("test", "Test", voice, text, styles.used_styles(text))

    def test_speak(self):
        if req := self._test_request():
            self.load_model_async()
            self.queue.add(req)

    def export_mp3(self):
        """Fabrique le texte de l'onglet Tester et l'enregistre en MP3, sans le jouer."""
        req = self._test_request()
        if req is None:
            return
        folder = self._export_dir or QStandardPaths.writableLocation(QStandardPaths.MusicLocation)
        name = re.sub(r'[<>:"/\\|?*]', "_", req.voice) + ".mp3"
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("Exporter en MP3"), str(Path(folder) / name), "MP3 (*.mp3)")
        if not chosen:
            return
        path = Path(chosen)
        if path.suffix.lower() != ".mp3":  # la fenêtre a demandé pour le nom sans « .mp3 », pas pour celui-ci
            path = path.with_name(path.name + ".mp3")
            if path.exists() and QMessageBox.question(
                    self, tr("Exporter en MP3"),
                    tr("Remplacer le fichier « {file} » ?", file=path.name)) != QMessageBox.Yes:
                return
        self._export_dir = str(path.parent)
        self.export_btn.setEnabled(False)
        self.export_btn.setText(tr("Export MP3 en cours..."))
        self.load_model_async()

        def work():
            try:
                save_mp3(path, self.queue.render(req), SAMPLE_RATE)
            except Cancelled:  # fermeture de l'appli
                return
            except Exception as exc:
                log.exception("Export MP3 impossible")
                self.bridge.mp3_exported.emit(str(path), explain(exc))
            else:
                self.bridge.mp3_exported.emit(str(path), "")

        threading.Thread(target=work, daemon=True).start()

    def _on_mp3_exported(self, path: str, error: str):
        self.export_btn.setText("💾 " + tr("Exporter en MP3") + "...")
        self.export_btn.setEnabled(True)
        if error:
            QMessageBox.warning(self, tr("Exporter en MP3"), tr("Export MP3 impossible : {error}", error=error))
        else:
            self.statusBar().showMessage(tr("MP3 enregistré : {file}", file=path), 15000)

    def _simulate_chat(self, text: str):
        channel = self.channel_edit.text().strip().lower() or "moi"
        msg = ChatMessage(channel, channel, text, channel, {"badges": "broadcaster/1"})
        self._handle_chat(msg)

    # ---------------------------------------------------------------- twitch
    def _save_twitch_fields(self):
        for platform, edit in self.channel_edits.items():
            value = edit.text().strip()
            if platform == "twitch":
                value = value.lstrip("#").lower()
            self.config[platform]["channel"] = value
        self.config["chat"]["auto_connect"] = self.auto_connect.isChecked()
        save_config(self.config)

    @property
    def chat(self):
        """Client Twitch connecté (compatibilité)."""
        return self.chats.get("twitch")

    def _stop_chats(self):
        chat_base.stop_all(self.chats.values())
        self.chats = {}
        self.chat_states = {}

    def _chat_state(self, platform: str) -> str:
        if platform in self.chats:
            return self.chat_states.get(platform, CONNECTING)
        return DISCONNECTED if self.channel_edits[platform].text().strip() else EMPTY

    def _refresh_chat_row(self, platform: str) -> None:
        """Pastille (rouge/jaune/orange/vert), bouton et champ d'une plateforme."""
        state = self._chat_state(platform)
        dot = self.chat_dots[platform]
        dot.setStyleSheet(f"color: {STATE_COLORS[state]}")
        dot.setToolTip({
            CONNECTED: tr("connecté"),
            CONNECTING: tr("connexion en cours / en attente du live"),
            WAITING: tr("connexion en cours / en attente du live"),
            DISCONNECTED: tr("déconnecté"),
            EMPTY: tr("chaîne non remplie"),
        }[state])
        connected = platform in self.chats
        btn = self.chat_buttons[platform]
        btn.setText(tr("Déconnecter") if connected else tr("Connecter"))
        btn.setEnabled(connected or state != EMPTY)
        self.channel_edits[platform].setEnabled(not connected)
        self.connect_btn.setText(tr("Tout déconnecter") if self.chats else tr("Tout connecter"))

    def _start_platform(self, platform: str) -> bool:
        cls = globals()[PLATFORMS[platform][1]]  # lu ici pour que les tests puissent le remplacer
        emit = self.bridge.chat_status.emit
        holder: dict = {}

        def on_status(text, p=platform):
            client = holder.get("client")
            emit(p, text, getattr(client, "state", CONNECTING), client)

        client = cls(self.config[platform]["channel"], self._handle_chat, on_status)
        holder["client"] = client
        self.chats[platform] = client  # avant start() : ses premiers messages d'état comptent
        self.chat_states[platform] = CONNECTING
        try:
            client.start()
        except ValueError as exc:
            self.chats.pop(platform, None)
            self.chat_states.pop(platform, None)
            self.chat_status_labels[platform].setText(str(exc))
            self._refresh_chat_row(platform)
            return False
        self._refresh_chat_row(platform)
        return True

    def _before_connect(self) -> None:
        if not self.library.names():
            QMessageBox.information(self, tr("Aucune voix"), tr("Crée d'abord une voix dans l'onglet Voix."))
        self.load_model_async()

    def connect_platform(self, platform: str) -> None:
        if platform in self.chats:
            return
        self._save_twitch_fields()
        if not self.config[platform].get("channel"):
            self._refresh_chat_row(platform)
            return
        self._before_connect()
        self._start_platform(platform)

    def connect_filled_platforms(self) -> None:
        """Au lancement : connecte chaque plateforme dont la chaîne est remplie, sans rien demander.
        Une plateforme en échec ne gêne ni les autres, ni le lancement."""
        wanted = [p for p in PLATFORMS if str(self.config[p].get("channel") or "").strip()]
        if wanted and self.library.names():
            self.load_model_async()
        for platform in wanted:
            try:
                self._start_platform(platform)
            except Exception as exc:
                log.exception("Connexion automatique à %s impossible", PLATFORMS[platform][0])
                self.chats.pop(platform, None)
                self.chat_states.pop(platform, None)
                self.chat_status_labels[platform].setText(explain(exc))
                self._refresh_chat_row(platform)

    def disconnect_platform(self, platform: str) -> None:
        client = self.chats.pop(platform, None)
        self.chat_states.pop(platform, None)
        if client is not None:
            client.stop()
        self.chat_status_labels[platform].setText(tr("Déconnecté") if client else "")
        self._refresh_chat_row(platform)

    def toggle_platform(self, platform: str) -> None:
        """Bouton individuel : connecte ou déconnecte une seule plateforme."""
        if platform in self.chats:
            self.disconnect_platform(platform)
        else:
            self.connect_platform(platform)

    def toggle_chat(self):
        """Tout connecter (toutes les plateformes remplies, multi-live) ou tout déconnecter."""
        if self.chats:
            for platform in list(self.chats):
                self.disconnect_platform(platform)
            return
        self._save_twitch_fields()
        wanted = [p for p in PLATFORMS if self.config[p].get("channel")]
        if not wanted:
            QMessageBox.information(self, tr("Chaîne"), tr(
                "Indique le nom d'au moins une chaîne (Twitch, Kick, YouTube ou TikTok)."))
            return
        self._before_connect()
        for platform in wanted:
            self._start_platform(platform)

    def _handle_chat(self, msg: ChatMessage):
        """Appelé depuis le thread du chat."""
        if not self._tts_enabled:
            return
        if self.processor.is_skip(msg):
            self.queue.skip()
            self.bridge.event.emit("info", tr("{user} a passé le message en cours", user=msg.display_name))
            return
        req, reason = self.processor.process(msg)
        if req:
            self.queue.add(req)
        elif reason:
            self.bridge.event.emit("info", tr("Ignoré : {reason}", reason=reason))

    def _on_chat_status(self, platform: str, text: str, state: str = "", client=None):
        label = self.chat_status_labels.get(platform)
        if label is None:
            return
        current = self.chats.get(platform)
        if current is not None and (client is None or client is current):
            if state:
                self.chat_states[platform] = state
            label.setText(text)
            self._refresh_chat_row(platform)
        elif current is None and (state == DISCONNECTED or not state):
            label.setText(text)  # message tardif d'un client arrêté : seul « Déconnecté » compte
        log.info("%s : %s", PLATFORMS.get(platform, (platform,))[0], text)

    def _toggle_pause(self, paused: bool):
        self.queue.set_paused(paused)
        self.pause_btn.setText("▶ " + tr("Reprendre") if paused else "⏸ " + tr("Pause"))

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
        self.queue_label.setText(tr("En attente : {count}", count=self.queue.pending()))

    def manual_text(self) -> str:
        return build_manual(self.config, self.library.names())

    def open_config_dir(self):
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(CONFIG_DIR)))

    def show_manual(self):
        ManualDialog(self, self.manual_text()).exec()

    def _update_syntax_help(self):
        cmd = self.config["tts"]["command"]
        names = self.library.names()
        example = names[0].lower() if names else tr("nomdelavoix")
        msg = tr("ton message")
        # \u200e (marque gauche-à-droite) : la commande reste lisible au milieu d'un texte arabe ou ourdou.
        iso = lambda s: f"\u200e{s}\u200e"
        txt = tr("Syntaxe dans le chat : {example} (voix par défaut)", example=f"<b>{iso(cmd + ' ' + msg)}</b>")
        if self.config["tts"].get("allow_voice_choice", True):
            txt += " " + tr("ou {example}", example=f"<b>{iso(f'{cmd} {example}: {msg}')}</b>")
        if self.config["tts"].get("allow_styles", True):
            emotions = " ".join(f"({s.key})" for s in styles.STYLES.values() if s.emotion)
            effects = " ".join(f"({s.key})" for s in styles.STYLES.values() if not s.emotion)
            txt += "<br>" + tr("Variations : {example}, cumulables, ex. {combo}",
                               example=f"<b>{iso(cmd + ' (angry) ' + msg)}</b>", combo=iso("(fear)(echo)"))
            txt += "<br>" + tr("Émotions : {list}", list=emotions)
            txt += "<br>" + tr("Effets : {list}", list=effects)
            txt += "<br>" + tr(
                "Bruitage : {sound}. Tout se place n'importe où dans le message, {normal} remet la voix normale.",
                sound="(fart) (burp)", normal="(normal)",
            )
            txt += "<br>" + tr(
                "Changer de voix ou de langue pour la suite du message : {voice} {lang}",
                voice=iso(f"(vox:{example})"), lang=iso("(lang:en)"),
            )
        if names:
            txt += "<br>" + tr("Voix disponibles : {list}", list=", ".join(names))
        self.syntax_label.setText(txt)

    # ---------------------------------------------------------------- settings
    def _fill_outputs(self, selected: str | int | None, convert: bool = False) -> None:
        """Liste des sorties audio, enregistrées par leur nom : les numéros changent à chaque branchement."""
        try:
            devices = list_output_devices()
        except Exception as exc:
            log.error("Impossible de lister les sorties audio : %s", exc)
            devices = []
        found = find_output(selected, devices)
        if convert and found and selected != found[1]:  # ancien réglage : un numéro
            log.info("Sortie audio %r enregistrée par son nom : %s", selected, found[1])
            self.config["audio"]["output_device"] = found[1]
            save_config(self.config)
        self.s_device.clear()
        self.s_device.addItem(tr("Périphérique par défaut du système"), None)
        for _, name in devices:
            if self.s_device.findData(name) < 0:
                self.s_device.addItem(name, name)
        if found is None and selected not in (None, ""):  # gardée : elle sera peut-être rebranchée
            self.s_device.addItem(tr("{name} (introuvable)", name=selected), selected)
        self.s_device.setCurrentIndex(max(0, self.s_device.findData(found[1] if found else selected)))

    def refresh_outputs(self) -> None:
        try:
            done = self.queue.refresh_outputs()
        except Exception as exc:
            log.exception("Liste des sorties audio")
            self.statusBar().showMessage("❌ " + explain(exc), 8000)
            return
        if not done:
            self.statusBar().showMessage(tr("Un message est en cours de lecture : réessaie juste après."), 6000)
            return
        self._fill_outputs(self.s_device.currentData())
        self.statusBar().showMessage(tr("Liste des sorties audio à jour."), 4000)

    def save_settings(self):
        t, a, m = self.config["tts"], self.config["audio"], self.config["model"]
        command = self.s_command.text().strip()
        if not command or " " in command:
            QMessageBox.warning(self, tr("Commande"), tr("La commande doit être un seul mot, ex. !tts"))
            return
        t["command"] = command
        t["skip_command"] = self.s_skip.text().strip()
        t["default_voice"] = self.s_default_voice.currentText()
        t["allow_voice_choice"] = self.s_allow_choice.isChecked()
        t["allow_styles"] = self.s_allow_styles.isChecked()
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
        a["keep_open"] = self.s_keep_open.isChecked()
        a["speed"] = round(self.s_speed.value(), 2)
        a["temperature"] = round(self.s_temp.value(), 2)
        new_dev = self.s_compute.currentData()
        restart = new_dev != m.get("device", "auto") and self.engine.loaded
        m["device"] = new_dev
        self.config["updates"]["check_on_start"] = self.s_check_updates.isChecked()
        new_lang = self.s_language.currentData()
        lang_changed = i18n.resolve(new_lang) != i18n.current_language()
        self.config["ui"]["language"] = new_lang
        save_config(self.config)
        self.queue.apply_output_settings()  # sortie gardée ouverte décochée ou changée : rendue
        self._refresh_voices()
        msg = tr("Paramètres enregistrés.")
        if restart:
            msg += " " + tr("Le changement de calcul (GPU/processeur) sera pris en compte au prochain lancement.")
        self.statusBar().showMessage(msg, 6000)
        if lang_changed:
            self._offer_language_restart(i18n.resolve(new_lang))

    def _offer_language_restart(self, code: str):
        """La langue s'applique au redémarrage : on le propose, dans la nouvelle langue."""
        catalog = i18n.load_catalog(code)
        text = "Redémarrer Saumon-TTS maintenant pour changer la langue ?"
        ask = QMessageBox.question(self, "Saumon-TTS", catalog.get(text, text))
        if ask == QMessageBox.Yes:
            self._run_after_exit("restart")

    # ---------------------------------------------------------------- mise à jour
    def check_update_async(self, manual: bool = False):
        if self._update_busy:
            return
        if manual and updater.is_dev_checkout():
            QMessageBox.information(
                self, tr("Mise à jour"),
                tr("Ce dossier est un clone git : mets-le à jour avec « git pull »."),
            )
            return
        self._update_busy = True
        self.check_update_btn.setEnabled(False)
        if manual:
            self.statusBar().showMessage(tr("Recherche d'une mise à jour..."))

        def work():
            try:
                info = updater.check_for_update()
                self.bridge.update_checked.emit(info, "", manual)
            except Exception as exc:
                log.warning("Vérification de mise à jour impossible : %s", exc)
                self.bridge.update_checked.emit(None, explain(exc), manual)

        threading.Thread(target=work, daemon=True).start()

    def _on_update_checked(self, info, error: str, manual: bool):
        self._update_busy = False
        self.check_update_btn.setEnabled(True)
        self.statusBar().clearMessage()
        if error:
            if manual:
                QMessageBox.warning(self, tr("Mise à jour"), tr("Vérification impossible : {error}", error=error))
            return
        self._update_info = info
        if info is None:
            self.update_btn.hide()
            self.version_label.setText(tr("Version installée : {version} (la plus récente)", version=__version__))
            if manual:
                QMessageBox.information(
                    self, tr("Mise à jour"), tr("Tu as déjà la dernière version ({version}).", version=__version__)
                )
            return
        log.info("Nouvelle version disponible : %s", info.version)
        self.version_label.setText(
            tr("Version installée : {version} — nouvelle version {new} disponible",
               version=__version__, new=info.version)
        )
        self.update_btn.setText("⬆ " + tr("Version {new} disponible", new=info.version))
        self.update_btn.show()
        if manual or update_dialog.should_pop_up(info.version, self.config["updates"].get("skipped_version", "")):
            self._offer_update()

    def _offer_update(self):
        """Fenêtre « Nouvelle version disponible » : mettre à jour, plus tard, ou ignorer cette version."""
        info = self._update_info
        if info is None or self._update_busy:
            return
        modal = QApplication.activeModalWidget()
        if modal is not None and modal is not self:  # une autre question est ouverte : on attend qu'elle soit fermée
            QTimer.singleShot(1000, self._offer_update)
            return
        choice = self._ask_update(info)
        if choice == update_dialog.UPDATE:
            self.start_update(info)
        elif choice == update_dialog.SKIP:
            log.info("Version %s ignorée au lancement", info.version)
            self.config["updates"]["skipped_version"] = info.version
            save_config(self.config)

    def _ask_update(self, info) -> str:
        return update_dialog.UpdateDialog(info, self).ask()

    def start_update(self, info):
        self._update_busy = True
        self.check_update_btn.setEnabled(False)
        self.update_btn.setEnabled(False)

        def progress(done, total):
            pct = f" {done * 100 // total} %" if total else ""
            self.bridge.update_progress.emit(tr("Téléchargement de la version {new}...", new=info.version) + pct)

        def work():
            try:
                result = updater.download_and_apply(info, progress=progress)
                self.bridge.update_done.emit(result, "")
            except Exception as exc:
                log.exception("Mise à jour impossible")
                self.bridge.update_done.emit(None, explain(exc))

        threading.Thread(target=work, daemon=True).start()

    def _on_update_progress(self, text: str):
        self.statusBar().showMessage(text)

    def _on_update_done(self, result, error: str):
        self._update_busy = False
        self.check_update_btn.setEnabled(True)
        self.update_btn.setEnabled(True)
        self.statusBar().clearMessage()
        if error:
            QMessageBox.warning(self, tr("Mise à jour impossible"), error)
            return
        self.update_btn.hide()
        self._update_info = None
        log.info("Mise à jour installée : %s -> %s", result.old_version, result.new_version)
        self.version_label.setText(
            tr("Version {new} installée : redémarre Saumon-TTS pour l'utiliser", new=result.new_version)
        )
        if result.needs_install:
            self._ask_install(tr("La version {new} est installée, mais ses dépendances ont changé.",
                                 new=result.new_version))
            return
        ask = QMessageBox.question(
            self, tr("Mise à jour installée"),
            tr("La version {new} est installée. Redémarrer Saumon-TTS maintenant ?", new=result.new_version),
        )
        if ask == QMessageBox.Yes:
            self._run_after_exit("restart")

    def _ask_install(self, reason: str, title: str = ""):
        """Les dépendances doivent être installées : propose de le faire."""
        title = title or tr("Mise à jour installée")
        if sys.platform == "win32":
            ask = QMessageBox.question(
                self, title,
                reason + "\n\n"
                + tr("Saumon-TTS va se fermer pour faire l'installation, puis se relancer tout seul. Continuer ?"),
            )
            if ask == QMessageBox.Yes:
                self._run_after_exit("install")
        else:
            QMessageBox.information(
                self, title,
                reason + "\n\n"
                + tr("Ferme Saumon-TTS, puis lance « bash install.sh » dans le dossier de l'application."),
            )

    def _run_after_exit(self, what: str):
        """Relance l'application, ou l'installation (Windows), puis ferme la fenêtre."""
        root = str(updater.APP_ROOT)
        try:
            if what == "install":
                windows_install.launch_repair(updater.APP_ROOT)  # attend que l'application soit fermée
            else:
                kwargs = {"cwd": root}
                if sys.platform == "win32":
                    kwargs["creationflags"] = subprocess.DETACHED_PROCESS
                else:
                    kwargs["start_new_session"] = True
                subprocess.Popen([sys.executable, os.path.join(root, "main.py")], **kwargs)
        except Exception as exc:
            log.exception("Relance impossible")
            QMessageBox.warning(
                self, tr("Relance impossible"), f"{explain(exc)}\n\n" + tr("Relance Saumon-TTS à la main.")
            )
            return
        self.close()
        QApplication.quit()

    def closeEvent(self, event):
        self._stop_chats()
        self.queue.shutdown()  # avant le moteur : la synthèse en cours s'arrête au morceau suivant
        self.engine.close()
        super().closeEvent(event)


def setup_language(app: QApplication, config: dict) -> str:
    """Choisit la langue de l'interface ; droite à gauche pour l'arabe et l'ourdou."""
    code = i18n.set_language(i18n.resolve(config["ui"].get("language", "auto")))
    app.setLayoutDirection(Qt.RightToLeft if i18n.is_rtl(code) else Qt.LeftToRight)
    # Boutons standard de Qt (Oui, Non, Annuler...) dans la langue choisie.
    from PySide6.QtCore import QLibraryInfo, QTranslator

    translator = QTranslator(app)
    qt_dir = QLibraryInfo.path(QLibraryInfo.TranslationsPath)
    qt_code = {"zh": "zh_CN", "pt": "pt_BR"}.get(code, code)
    if translator.load(f"qtbase_{qt_code}", qt_dir):
        app.installTranslator(translator)
    log.info("Langue de l'interface : %s", code)
    return code


def run() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    for note in paths.MIGRATION_LOG:
        log.info(note)
    if sys.platform == "win32":
        # Sans cela, la barre des tâches affiche l'icône de Python au lieu de la nôtre.
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SaumonTTS.App")
        except Exception:
            pass
    app = QApplication([])
    app.setApplicationName("Saumon-TTS")
    setup_language(app, load_config())
    app.setWindowIcon(QIcon(str(ASSETS_DIR / "icon.png")))
    win = MainWindow()
    win.show()
    win.show_startup_notices()
    return app.exec()
