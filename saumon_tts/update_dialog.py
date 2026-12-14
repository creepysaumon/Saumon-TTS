"""Fenêtre « Nouvelle version disponible », montrée au lancement comme dans OBS.

Elle affiche la version, les nouveautés de la release GitHub et trois choix :
mettre à jour maintenant, plus tard (redemandé au prochain lancement), ou ignorer
cette version (plus de fenêtre au lancement jusqu'à la version suivante).
Elle ne fait qu'afficher et rendre le choix : la mise à jour reste dans gui.py et updater.py.
"""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout

from . import __version__
from .i18n import tr

UPDATE, LATER, SKIP = "update", "later", "skip"


def should_pop_up(new_version: str, skipped_version: str) -> bool:
    """Au lancement : pas de fenêtre pour la version que l'utilisateur a choisi d'ignorer."""
    return new_version != (skipped_version or "").strip().lstrip("v")


class UpdateDialog(QDialog):
    def __init__(self, info, parent=None, current: str = __version__):
        super().__init__(parent)
        self.choice = LATER  # fermer la fenêtre = plus tard
        self.setWindowTitle(tr("Nouvelle version disponible"))
        self.setMinimumSize(520, 420)
        layout = QVBoxLayout(self)

        title = QLabel(tr("La version {new} est disponible (tu as la {version}).",
                          new=f"<b>{info.version}</b>", version=current))
        title.setStyleSheet("font-size:15px")
        layout.addWidget(title)
        layout.addWidget(QLabel(tr("Tes réglages, tes voix et le modèle sont conservés.")))

        layout.addWidget(QLabel("<b>" + tr("Nouveautés") + "</b>"))
        self.notes = QTextBrowser()
        self.notes.setOpenExternalLinks(True)
        if info.notes.strip():
            self.notes.setMarkdown(info.notes)
        else:
            self.notes.setHtml(f"<a href='{info.page_url}'>{tr('Voir les nouveautés')}</a>")
        layout.addWidget(self.notes, 1)
        link = QLabel(f"<a href='{info.page_url}'>{tr('Voir la page de la version sur GitHub')}</a>")
        link.setOpenExternalLinks(True)
        layout.addWidget(link)

        # Ordre fixe sur tous les systèmes : ignorer à gauche, mettre à jour à droite (bouton par défaut).
        buttons = QHBoxLayout()
        self.skip_btn = QPushButton(tr("Ignorer cette version"))
        self.later_btn = QPushButton(tr("Plus tard"))
        self.update_btn = QPushButton(tr("Mettre à jour maintenant"))
        for btn, choice in ((self.skip_btn, SKIP), (self.later_btn, LATER), (self.update_btn, UPDATE)):
            btn.setAutoDefault(False)
            btn.clicked.connect(lambda _=False, c=choice: self._done(c))
        self.update_btn.setDefault(True)
        buttons.addWidget(self.skip_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.later_btn)
        buttons.addWidget(self.update_btn)
        layout.addLayout(buttons)

    def showEvent(self, event):
        super().showEvent(event)
        self.update_btn.setFocus()

    def _done(self, choice: str):
        self.choice = choice
        self.accept() if choice == UPDATE else self.reject()

    def ask(self) -> str:
        self.exec()
        return self.choice
