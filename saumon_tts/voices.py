"""Bibliothèque de voix clonées : config/voices/<slug>/{meta.json, sample_*.wav, voix.pt}.

Quand un extrait est nettoyé (voir cleanup.py), sa version d'origine est gardée dans
config/voices/<slug>/originaux/, au même endroit relatif.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sys
import threading
import time
import unicodedata
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .audio_io import prepare_sample
from .i18n import tr
from .paths import VOICES_DIR, retry, write_text_atomic

log = logging.getLogger(__name__)

# Windows refuse de remplacer un fichier en cours de lecture : les fils de l'appli (interface,
# chats, synthèse) lisent et écrivent les meta.json chacun leur tour.
_CARD_LOCK = threading.Lock()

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
ORIGINALS = "originaux"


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


def voice_key(name: str) -> str:
    """Identité d'une voix : deux noms de même clé désignent la même voix. Majuscules, accents
    latins, ponctuation et émojis ne comptent pas ; toutes les écritures (« Саша », « 小明 ») oui."""
    out: list[str] = []
    for c in unicodedata.normalize("NFKD", name).casefold():
        if unicodedata.combining(c) and (not out or out[-1].isascii()):
            continue  # accent sur une lettre latine ; ailleurs, il change souvent le mot
        out.append(c if unicodedata.category(c)[0] in "LNM" else "_")
    key = re.sub(r"_+", "_", "".join(out)).strip("_")
    return key or re.sub(r"\s", "", name)  # que des émojis


def folder_name(name: str) -> str:
    """Dossier d'une nouvelle voix : lisible, et propre à ce nom même s'il n'est pas en lettres latines."""
    key = voice_key(name)
    if key.isascii():
        return slugify(name)
    return f"{slugify(name)}_u{hashlib.sha1(key.encode()).hexdigest()[:8]}"


def find_name(names: list[str], wanted: str) -> str | None:
    """Voix désignée dans le chat. « bob » trouve aussi « Bob Ω », s'il n'y a pas d'hésitation."""
    key = voice_key(wanted)
    for name in names:
        if voice_key(name) == key:
            return name
    if not re.fullmatch(r"[a-z0-9_]+", key):
        return None
    close = [n for n in names if slugify(n) == key and re.search(r"[a-z0-9]", voice_key(n))]
    return close[0] if len(close) == 1 else None


ENGINE_EXPRESSIVE = "expressif"
ENGINE_CLASSIC = "classique"
ENGINE_LIGHT = "leger"
ENGINES = (ENGINE_LIGHT, ENGINE_EXPRESSIVE, ENGINE_CLASSIC)  # le premier : choix par défaut des nouvelles voix


@dataclass
class Voice:
    name: str
    language: str = "fr"
    consent: bool = False
    created: float = field(default_factory=time.time)
    samples: list[str] = field(default_factory=list)
    duration: float = 0.0
    folder: Path | None = None
    # Moteur de cette voix : "leger" (Qwen3-TTS compressé, par défaut), "expressif" (VoxCPM2, joue
    # mieux les émotions) ou "classique" (XTTS, parfois plus fidèle au timbre).
    engine: str = ENGINE_LIGHT
    # Extraits nettoyés (musique et bruit retirés) : None = jamais fait (voix d'avant la 0.3.2,
    # l'application s'en charge toute seule), False = l'utilisateur n'en veut pas.
    cleaned: bool | None = None

    @property
    def is_classic(self) -> bool:
        return self.engine == ENGINE_CLASSIC

    @property
    def is_light(self) -> bool:
        return self.engine == ENGINE_LIGHT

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

    def all_samples(self) -> list[str]:
        """Tous les extraits (voix et émotions), en chemins relatifs au dossier de la voix."""
        found = [s for s in self.samples if (self.folder / s).is_file()]
        for style in self.styles_with_samples():
            found += [Path(p).relative_to(self.folder).as_posix() for p in self.style_samples(style)]
        return found

    def has_originals(self) -> bool:
        root = self.folder / ORIGINALS
        return root.is_dir() and any(root.rglob("*.wav"))

    def drop_caches(self) -> None:
        """Les extraits ont changé : les moteurs doivent réanalyser la voix."""
        for cache in (self.latents_path, self.cond_path, self.folder / "leger.npz",
                      *self.folder.glob("styles/*/latents.pt"), *self.folder.glob("styles/*/leger.npz")):
            cache.unlink(missing_ok=True)

    def styles_with_samples(self) -> list[str]:
        root = self.folder / "styles"
        if not root.is_dir():
            return []
        return sorted(d.name for d in root.iterdir() 
                      if d.is_dir() and not d.name.endswith(".tmp") and any(d.glob("*.wav")))

    @property
    def cond_path(self) -> Path:
        """Cache de l'analyse de la voix par le modèle (recalculé si les extraits changent)."""
        return self.folder / "voix.pt"

    def save(self) -> None:
        data = asdict(self)
        data.pop("folder")
        with _CARD_LOCK:
            write_text_atomic(self.folder / "meta.json", json.dumps(data, indent=2, ensure_ascii=False))


def _read_card(meta: Path) -> dict:
    """Contenu de meta.json. Lève OSError, ValueError ou TypeError s'il est inutilisable."""
    with _CARD_LOCK:
        text = retry(lambda: meta.read_text(encoding="utf-8-sig"), 3)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise TypeError("meta.json : objet attendu")
    samples, duration = data.get("samples", []), data.get("duration", 0.0)
    if not (isinstance(data.get("name"), str) and data["name"].strip()
            and isinstance(data.get("language", "fr"), str)
            and isinstance(samples, list) and all(isinstance(s, str) for s in samples)
            and isinstance(duration, (int, float))):
        raise TypeError("meta.json : valeurs invalides")
    return data


def _read_voice(meta: Path) -> Voice:
    """Voix décrite par meta.json (mêmes erreurs que _read_card)."""
    data = _read_card(meta)
    # Sans moteur indiqué : voix créée quand le classique était le seul, ou le choix
    # par défaut. On l'écrit, pour qu'elle le garde.
    outdated = "engine" not in data or data.get("language") in LEGACY_LANGUAGES
    data.setdefault("engine", ENGINE_CLASSIC)
    known = {f.name for f in fields(Voice)} - {"folder"}  # champ d'une version plus récente : ignoré
    voice = Voice(folder=meta.parent, **{k: v for k, v in data.items() if k in known})
    if outdated:
        voice.language = LEGACY_LANGUAGES.get(voice.language, voice.language)
        try:
            voice.save()
        except OSError:
            pass
    return voice


class VoiceLibrary:
    def __init__(self, root: Path = VOICES_DIR, legacy_root: Path | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Ancien emplacement des voix (≤ 0.2.0) : data/voices/, à côté de config/.
        # Une copie restée là serait remise dans config/ au lancement suivant.
        if legacy_root is None and self.root.parent.name == "config":
            legacy_root = self.root.parent.parent / "data" / "voices"
        self.legacy_root = Path(legacy_root) if legacy_root else None
        self._reported: set[Path] = set()  # voix illisibles déjà signalées dans le journal

    def list(self) -> list[Voice]:
        return self._scan()[0]

    def unreadable(self) -> list[Path]:
        """Dossiers des voix dont la fiche (meta.json) est abîmée ; leurs extraits sont toujours là."""
        return self._scan()[1]

    def _scan(self) -> tuple[list[Voice], list[Path]]:
        voices, broken = [], []
        for meta in sorted(self.root.glob("*/meta.json")):
            try:
                voices.append(_read_voice(meta))
            except (OSError, ValueError, TypeError) as exc:
                broken.append(meta.parent)
                if meta.parent not in self._reported:
                    self._reported.add(meta.parent)
                    log.error("Voix illisible, extraits gardés dans %s (%s)", meta.parent, exc)
        return sorted(voices, key=lambda v: v.name.lower()), broken

    def names(self) -> list[str]:
        return [v.name for v in self.list()]

    def get(self, name: str) -> Voice | None:
        key = voice_key(name)
        for v in self.list():
            if voice_key(v.name) == key:
                return v
        return None

    def create(self, name: str, files: list[str], language: str, consent: bool,
               engine: str = ENGINE_LIGHT, cleaner=None) -> Voice:
        """cleaner (cleanup.Cleaner) : retire la musique et le bruit de fond des extraits."""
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

        folder = self.root / folder_name(name)
        if folder.exists() and not (folder / "meta.json").exists():
            remove_tree(folder)  # reste d'une voix supprimée : on repart de zéro
        n = 2
        while folder.exists():
            folder = self.root / f"{folder_name(name)}_{n}"
            n += 1
        folder.mkdir(parents=True)
        if engine not in ENGINES:
            engine = ENGINE_LIGHT
        voice = Voice(name=name, language=language, consent=True, folder=folder, engine=engine,
                      cleaned=None if cleaner else False)
        try:
            for i, src in enumerate(files, 1):
                fname = f"sample_{i:02d}.wav"
                voice.duration += prepare_sample(src, str(folder / fname))
                voice.samples.append(fname)
            if voice.duration < MIN_TOTAL_SECONDS:
                raise ValueError(tr(
                    "Audio trop court ({seconds} s). Il faut au moins {minimum} s de parole, idéalement 15 à 30 s.",
                    seconds=f"{voice.duration:.1f}", minimum=f"{MIN_TOTAL_SECONDS:.0f}"))
            voice.save()
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        if cleaner:
            try:
                voice = self.clean(name, cleaner) or voice
            except Exception as exc:  # la voix marche quand même ; nouvel essai au prochain lancement
                log.warning("Extraits de « %s » non nettoyés : %s", name, exc)
        return voice

    # ------------------------------------------------------------------ nettoyage
    def to_clean(self) -> list[str]:
        """Voix dont les extraits n'ont jamais été nettoyés (créées avant la 0.3.2)."""
        return [v.name for v in self.list() if v.cleaned is None]

    def clean(self, name: str, cleaner, lock=None) -> Voice | None:
        """Nettoie tous les extraits d'une voix, toujours à partir des originaux.

        Le travail long se fait à côté ; `lock` (verrou du moteur) n'est pris que pour le
        remplacement des fichiers. Retourne la voix à jour, ou None si elle a été supprimée
        entre-temps. En cas d'erreur, rien n'est modifié.
        """
        v = self.get(name)
        if v is None:
            raise ValueError(tr("Voix introuvable : {name}", name=name))
        originals = v.folder / ORIGINALS
        tmp = v.folder.with_name(v.folder.name + ".tmp")  # effacé aussi par delete()
        remove_tree(tmp)
        try:
            work = []
            for rel in v.all_samples():
                current = v.folder / rel
                stamp = current.stat().st_mtime_ns
                source = originals / rel if (originals / rel).is_file() else current
                out = tmp / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                work.append((rel, stamp, source, cleaner(source, out)))
            with lock or contextlib.nullcontext():
                now = self.get(name)
                if now is None or now.created != v.created:
                    return None
                changed = False
                for rel, stamp, source, result in work:
                    current = now.folder / rel
                    if not current.is_file() or current.stat().st_mtime_ns != stamp:
                        continue  # extrait remplacé ou retiré pendant le nettoyage
                    if result.changed:
                        if source == current:
                            self._copy(current, originals / rel)
                        os.replace(tmp / rel, current)
                        changed = True
                    elif source != current:  # déjà propre : l'original suffit
                        self._copy(source, current)
                        changed = True
                if changed:
                    now.drop_caches()
                    now.duration = self._duration(now)
                now.cleaned = True
                now.save()
                return now
        except Exception:
            if self.get(name) is None:
                return None
            raise
        finally:
            remove_tree(tmp)

    def restore(self, name: str, lock=None) -> Voice:
        """Remet les extraits d'origine, d'avant le nettoyage."""
        with lock or contextlib.nullcontext():
            v = self.get(name)
            if v is None:
                raise ValueError(tr("Voix introuvable : {name}", name=name))
            originals = v.folder / ORIGINALS
            for rel in v.all_samples():
                if (originals / rel).is_file():
                    self._copy(originals / rel, v.folder / rel)
            v.drop_caches()
            v.duration = self._duration(v)
            v.cleaned = False
            v.save()
            remove_tree(originals)  # après save() : tout est déjà revenu à sa place
            return v

    @staticmethod
    def _copy(src: Path, dst: Path) -> None:
        """Copie sans jamais laisser un fichier à moitié écrit."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, part)
        os.replace(part, dst)

    @staticmethod
    def _duration(v: Voice) -> float:
        import soundfile as sf

        return sum(sf.info(p).duration for p in v.sample_paths)

    def _leftovers(self, name: str, folder: Path | None) -> list[Path]:
        """Tout ce qui appartient à cette voix : son dossier, ses dossiers temporaires,
        un doublon de même nom et l'ancienne copie dans data/voices/."""
        key, usual = voice_key(name), folder_name(name)
        found: list[Path] = []
        for root in (self.root, self.legacy_root):
            if root is None or not root.is_dir():
                continue
            for d in root.iterdir():
                if not d.is_dir():
                    continue
                base = d.name[:-4] if d.name.endswith(".tmp") else d.name
                same_folder = folder is not None and base == folder.name
                same_name, owner = False, None
                meta = d / "meta.json"
                if meta.is_file():
                    try:
                        owner = voice_key(_read_card(meta)["name"])
                        same_name = owner == key
                    except (OSError, ValueError, TypeError):
                        pass  # fiche abîmée : ses extraits ne s'effacent que si l'utilisateur le demande
                elif base == usual or re.fullmatch(re.escape(usual) + r"_\d+", base):
                    same_name = True  # dossier sans meta.json : reste d'une suppression ratée
                # « voix » dans l'ancien emplacement peut être une tout autre voix.
                if same_name or (same_folder and (owner is None or d == folder)):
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

    def set_style_samples(self, name: str, style: str, files: list[str], cleaner=None) -> float:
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
        if cleaner:
            try:
                for wav in sorted(tmp.glob("*.wav")):
                    out = wav.with_suffix(".propre")
                    if cleaner(wav, out).changed:
                        self._copy(wav, tmp / ORIGINALS / wav.name)
                        os.replace(out, wav)
            except Exception as exc:
                log.warning("Extrait d'émotion non nettoyé : %s", exc)
        self._drop_style(v, style)
        if (tmp / ORIGINALS).is_dir():
            kept = v.folder / ORIGINALS / "styles" / style
            kept.parent.mkdir(parents=True, exist_ok=True)
            (tmp / ORIGINALS).rename(kept)
        tmp.rename(d)
        return total

    @staticmethod
    def _drop_style(v: Voice, style: str) -> None:
        shutil.rmtree(v.style_dir(style), ignore_errors=True)
        shutil.rmtree(v.folder / ORIGINALS / "styles" / style, ignore_errors=True)

    def remove_style_samples(self, name: str, style: str) -> None:
        v = self.get(name)
        if v:
            self._drop_style(v, style)

    def update_language(self, name: str, language: str) -> None:
        v = self.get(name)
        if v:
            v.language = language
            v.save()
