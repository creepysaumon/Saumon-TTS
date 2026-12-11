"""Bibliothèque de voix clonées : data/voices/<slug>/{meta.json, sample_*.wav, latents.pt}."""

from __future__ import annotations

import json
import re
import shutil
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .audio_io import prepare_sample
from .paths import VOICES_DIR

LANGUAGES = {
    "fr": "Français", "en": "Anglais", "es": "Espagnol", "de": "Allemand",
    "it": "Italien", "pt": "Portugais", "pl": "Polonais", "tr": "Turc",
    "ru": "Russe", "nl": "Néerlandais", "cs": "Tchèque", "ar": "Arabe",
    "zh-cn": "Chinois", "hu": "Hongrois", "ko": "Coréen", "ja": "Japonais",
    "hi": "Hindi",
}

MIN_TOTAL_SECONDS = 6.0


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()
    return s or "voix"


@dataclass
class Voice:
    name: str
    language: str = "fr"
    consent: bool = False
    created: float = field(default_factory=time.time)
    samples: list[str] = field(default_factory=list)
    duration: float = 0.0
    folder: Path | None = None

    @property
    def sample_paths(self) -> list[str]:
        return [str(self.folder / s) for s in self.samples]

    @property
    def latents_path(self) -> Path:
        return self.folder / "latents.pt"

    def save(self) -> None:
        data = asdict(self)
        data.pop("folder")
        (self.folder / "meta.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )


class VoiceLibrary:
    def __init__(self, root: Path = VOICES_DIR):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[Voice]:
        voices = []
        for meta in sorted(self.root.glob("*/meta.json")):
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                voices.append(Voice(folder=meta.parent, **data))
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

    def create(self, name: str, files: list[str], language: str, consent: bool) -> Voice:
        name = name.strip()
        if not name:
            raise ValueError("Donne un nom à la voix.")
        if ":" in name:
            raise ValueError("Le nom ne doit pas contenir « : ».")
        if not consent:
            raise ValueError(
                "Tu dois confirmer que la personne dont c'est la voix a donné son accord."
            )
        if not files:
            raise ValueError("Ajoute au moins un fichier audio (mp3, wav...).")
        if self.get(name):
            raise ValueError(f"Une voix « {name} » existe déjà.")

        folder = self.root / slugify(name)
        n = 2
        while folder.exists():
            folder = self.root / f"{slugify(name)}_{n}"
            n += 1
        folder.mkdir(parents=True)
        voice = Voice(name=name, language=language, consent=True, folder=folder)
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

    def delete(self, name: str) -> None:
        v = self.get(name)
        if v and v.folder and v.folder.parent == self.root:
            shutil.rmtree(v.folder, ignore_errors=True)

    def update_language(self, name: str, language: str) -> None:
        v = self.get(name)
        if v:
            v.language = language
            v.save()
