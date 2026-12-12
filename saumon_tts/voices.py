"""Bibliothèque de voix clonées : config/voices/<slug>/{meta.json, sample_*.wav, voix.pt}."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .audio_io import prepare_sample
from .i18n import tr
from .paths import VOICES_DIR

LANGUAGES = {
    "fr": "Français", "en": "Anglais", "es": "Espagnol", "de": "Allemand",
    "it": "Italien", "pt": "Portugais", "pl": "Polonais", "tr": "Turc",
    "ru": "Russe", "nl": "Néerlandais", "ar": "Arabe", "zh": "Chinois",
    "ko": "Coréen", "ja": "Japonais", "hi": "Hindi", "da": "Danois", "el": "Grec",
    "fi": "Finnois", "he": "Hébreu", "ms": "Malais", "no": "Norvégien",
    "sv": "Suédois", "sw": "Swahili",
}
# Codes des anciennes versions (moteur XTTS) -> codes actuels ; cs/hu ne sont plus parlés.
LEGACY_LANGUAGES = {"zh-cn": "zh", "cs": "en", "hu": "en"}

MIN_TOTAL_SECONDS = 6.0


def remove_tree(path: Path, attempts: int = 5) -> bool:
    """Supprime un dossier pour de bon. Retourne True s'il n'existe plus.

    Sous Windows, un fichier en lecture seule ou encore ouvert un court instant
    (antivirus, indexation, lecture en cours) fait échouer shutil.rmtree : on
    retire l'attribut lecture seule et on réessaie plusieurs fois.
    """
    path = Path(path)

    def make_writable(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            func(p)
        except OSError:
            pass

    for i in range(attempts):
        if not path.exists():
            return True
        try:
            if path.is_dir() and not path.is_symlink():
                if sys.version_info >= (3, 12):
                    shutil.rmtree(path, onexc=make_writable)
                else:
                    shutil.rmtree(path, onerror=make_writable)
            else:
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
                path.unlink()
        except OSError:
            pass
        if not path.exists():
            return True
        time.sleep(0.1 * (i + 1))
    return not path.exists()


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()
    return s or "voix"


ENGINE_EXPRESSIVE = "expressif"
ENGINE_CLASSIC = "classique"
ENGINES = (ENGINE_EXPRESSIVE, ENGINE_CLASSIC)


@dataclass
class Voice:
    name: str
    language: str = "fr"
    consent: bool = False
    created: float = field(default_factory=time.time)
    samples: list[str] = field(default_factory=list)
    duration: float = 0.0
    folder: Path | None = None
    # Moteur de cette voix : "classique" (XTTS, le plus fidèle au timbre, par défaut)
    # ou "expressif" (Chatterbox, copie les intonations et joue mieux les émotions).
    engine: str = "classique"

    @property
    def is_classic(self) -> bool:
        return self.engine == ENGINE_CLASSIC

    @property
    def sample_paths(self) -> list[str]:
        return [str(self.folder / s) for s in self.samples]

    @property
    def latents_path(self) -> Path:
        return self.folder / "latents.pt"

    def style_dir(self, style: str) -> Path:
        return self.folder / "styles" / style

    def style_samples(self, style: str) -> list[str]:
        """Extraits où la voix joue une émotion (config/voices/<voix>/styles/<émotion>/)."""
        d = self.style_dir(style)
        return sorted(str(p) for p in d.glob("*.wav")) if d.is_dir() else []

    def styles_with_samples(self) -> list[str]:
        root = self.folder / "styles"
        if not root.is_dir():
            return []
        return sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*.wav")))

    @property
    def cond_path(self) -> Path:
        """Cache de l'analyse de la voix par le modèle (recalculé si les extraits changent)."""
        return self.folder / "voix.pt"

    def save(self) -> None:
        data = asdict(self)
        data.pop("folder")
        (self.folder / "meta.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )


class VoiceLibrary:
    def __init__(self, root: Path = VOICES_DIR, legacy_root: Path | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Ancien emplacement des voix (≤ 0.2.0) : data/voices/, à côté de config/.
        # Une copie restée là serait remise dans config/ au lancement suivant.
        if legacy_root is None and self.root.parent.name == "config":
            legacy_root = self.root.parent.parent / "data" / "voices"
        self.legacy_root = Path(legacy_root) if legacy_root else None

    def list(self) -> list[Voice]:
        voices = []
        for meta in sorted(self.root.glob("*/meta.json")):
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                voice = Voice(folder=meta.parent, **data)
                if voice.language in LEGACY_LANGUAGES:
                    voice.language = LEGACY_LANGUAGES[voice.language]
                    try:
                        voice.save()
                    except OSError:
                        pass
                voices.append(voice)
            except (OSError, json.JSONDecodeError, TypeError):
                continue
        return sorted(voices, key=lambda v: v.name.lower())

    def names(self) -> list[str]:
        return [v.name for v in self.list()]

    def get(self, name: str) -> Voice | None:
        key = slugify(name)
        for v in self.list():
            if slugify(v.name) == key:
                return v
        return None

    def create(self, name: str, files: list[str], language: str, consent: bool,
               engine: str = ENGINE_CLASSIC) -> Voice:
        name = name.strip()
        if not name:
            raise ValueError(tr("Donne un nom à la voix."))
        if ":" in name:
            raise ValueError(tr("Le nom ne doit pas contenir « : »."))
        if not consent:
            raise ValueError(
                tr("Tu dois confirmer que la personne dont c'est la voix a donné son accord.")
            )
        if not files:
            raise ValueError(tr("Ajoute au moins un fichier audio (mp3, wav...)."))
        if self.get(name):
            raise ValueError(tr("Une voix « {name} » existe déjà.", name=name))

        folder = self.root / slugify(name)
        if folder.exists() and not (folder / "meta.json").exists():
            remove_tree(folder)  # reste d'une voix supprimée : on repart de zéro
        n = 2
        while folder.exists():
            folder = self.root / f"{slugify(name)}_{n}"
            n += 1
        folder.mkdir(parents=True)
        if engine not in ENGINES:
            engine = ENGINE_CLASSIC
        voice = Voice(name=name, language=language, consent=True, folder=folder, engine=engine)
        try:
            for i, src in enumerate(files, 1):
                fname = f"sample_{i:02d}.wav"
                voice.duration += prepare_sample(src, str(folder / fname))
                voice.samples.append(fname)
            if voice.duration < MIN_TOTAL_SECONDS:
                raise ValueError(
                    f"Audio trop court ({voice.duration:.1f} s). Il faut au moins "
                    f"{MIN_TOTAL_SECONDS:.0f} s de parole, idéalement 15 à 30 s."
                )
            voice.save()
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return voice

    def _leftovers(self, name: str, folder: Path | None) -> list[Path]:
        """Tout ce qui appartient à cette voix : son dossier, ses dossiers temporaires,
        un doublon de même nom et l'ancienne copie dans data/voices/."""
        key = slugify(name)
        found: list[Path] = []
        for root in (self.root, self.legacy_root):
            if root is None or not root.is_dir():
                continue
            for d in root.iterdir():
                if not d.is_dir():
                    continue
                base = d.name[:-4] if d.name.endswith(".tmp") else d.name
                same_folder = folder is not None and base == folder.name
                same_name = False
                meta = d / "meta.json"
                if meta.is_file():
                    try:
                        same_name = slugify(json.loads(meta.read_text(encoding="utf-8")).get("name", "")) == key
                    except (OSError, ValueError, AttributeError):
                        pass
                elif base == key or re.fullmatch(re.escape(key) + r"_\d+", base):
                    same_name = True  # dossier sans meta.json : reste d'une suppression ratée
                if same_folder or same_name:
                    found.append(d)
        return found

    def delete(self, name: str) -> None:
        """Supprime la voix et absolument tout ce qui la concerne sur le disque.

        Après ça, une nouvelle voix du même nom peut être créée tout de suite. Lève
        OSError si un fichier n'a pas pu être supprimé (fichier ouvert ailleurs...).
        """
        v = self.get(name)
        folder = v.folder if v else None
        failed = [d for d in self._leftovers(v.name if v else name, folder) if not remove_tree(d)]
        if failed:
            raise OSError(tr(
                "Impossible de supprimer complètement la voix « {name} » : {path} est peut-être "
                "ouvert dans un autre programme. Ferme-le puis réessaie.",
                name=name, path=failed[0]))

    def set_engine(self, name: str, engine: str) -> Voice:
        """Change le moteur d'une voix (ses extraits restent, seul le cache change)."""
        if engine not in ENGINES:
            raise ValueError(engine)
        v = self.get(name)
        if v is None:
            raise ValueError(tr("Voix introuvable : {name}", name=name))
        v.engine = engine
        v.save()
        return v

    def set_style_samples(self, name: str, style: str, files: list[str]) -> float:
        """Remplace les extraits d'émotion d'une voix. Retourne la durée totale."""
        v = self.get(name)
        if v is None:
            raise ValueError(tr("Voix introuvable : {name}", name=name))
        if not files:
            raise ValueError(tr("Ajoute au moins un fichier audio."))
        d = v.style_dir(style)
        tmp = d.with_name(d.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            total = 0.0
            for i, src in enumerate(files, 1):
                total += prepare_sample(src, str(tmp / f"sample_{i:02d}.wav"))
            if total < 2.0:
                raise ValueError(tr(
                    "Extrait trop court ({seconds} s) : il faut au moins 2 s, idéalement 6 à 15 s.",
                    seconds=f"{total:.1f}",
                ))
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        return total

    def remove_style_samples(self, name: str, style: str) -> None:
        v = self.get(name)
        if v:
            shutil.rmtree(v.style_dir(style), ignore_errors=True)

    def update_language(self, name: str, language: str) -> None:
        v = self.get(name)
        if v:
            v.language = language
            v.save()
