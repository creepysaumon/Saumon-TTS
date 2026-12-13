"""Mots interdits : mots entiers, malgré les accents, la ponctuation et les chiffres glissés dedans.

« con » bloque « CON ! », « c.o.n », « c0n » et « cons », pas « content ». « con* » bloque aussi
« content » : l'étoile remplace le début ou la fin du mot.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Écritures sans espaces entre les mots : chinois, japonais, coréen, thaï, lao, khmer, birman.
NO_SPACES = r"฀-໿က-႟ក-៿぀-ヿ㐀-鿿가-힯"

# Lettres souvent remplacées par un chiffre ou un signe.
_LOOKALIKE = {"a": "a4@", "b": "b8", "e": "e3€", "g": "g9", "i": "i1!", "l": "l1", "o": "o0", "s": "s5$", "t": "t7"}
_IN_WORD = r"[-_.,*~·•+=/\\]{0,3}"  # signes tolérés entre deux lettres (« mer-de »)
_LIGATURES = str.maketrans({"œ": "oe", "æ": "ae", "ø": "o", "ł": "l", "ı": "i"})
_LONG_NAME = 5  # lettres : mot cherché aussi au milieu d'un pseudo, qui n'a pas d'espaces


def _plain(text: str) -> str:
    """Minuscules, sans accents ni caractères invisibles. Les voyelles des autres écritures restent."""
    text = unicodedata.normalize("NFKD", text).casefold().translate(_LIGATURES)
    text = "".join(c for c in text if not "̀" <= c <= "ͯ" and unicodedata.category(c) != "Cf")
    return unicodedata.normalize("NFC", text)


def _letters(word: str) -> str:
    """« merde » : chaque lettre, son sosie, répétée exprès ou séparée par un signe."""
    parts = []
    for run in re.finditer(r"(.)\1*", word):
        char, count = run[1], len(run[0])
        one = f"[{re.escape(_LOOKALIKE.get(char, char))}]"
        more = f"(?:{_IN_WORD}{one})"
        # « sale » ne doit pas bloquer « salle » : une lettre n'est « allongée » qu'à partir de trois.
        parts.append(f"{one}(?:{more}{{2,}})?" if count == 1 else f"{one}{more}{{{count - 1},}}")
    return _IN_WORD.join(parts)


@lru_cache(maxsize=512)
def _pattern(entry: str) -> tuple[re.Pattern, bool, bool, bool] | None:
    """(motif, mot entier à gauche, à droite, contient des lettres)."""
    word = " ".join(_plain(entry).split())
    left, right = word.startswith("*"), word.endswith("*")
    word = word.strip("* ")
    if not word:
        return None
    if re.search(f"[{NO_SPACES}]", word) or not all(c.isalnum() or c in " -'’" or unicodedata.category(c)[0] == "M"
                                                  for c in word):
        return re.compile(re.escape(word)), False, False, False  # écrit tel quel, n'importe où
    words = [w for w in re.split(r"[ \-'’]+", word) if w]
    body = r"[\W_]*".join(map(_letters, words)) if " " not in word else r"[\W_]+".join(map(_letters, words))
    if len(words) == 1 and len(word) >= 3:  # « m e r d e »
        spaced = r"[\W_]+".join(f"[{re.escape(_LOOKALIKE.get(c, c))}]" for c in word)
        body = f"(?:{body}|{spaced})"
    has_letters = any(c.isalpha() for c in word)
    return re.compile(body + ("[sx]?" if has_letters and not right else "")), not left, not right, has_letters


def _glued(text: str, i: int, name: bool) -> bool:
    """Le caractère voisin fait-il partie du même mot ? Dans un pseudo, un chiffre non (« zut59 »)."""
    if not 0 <= i < len(text):
        return False
    c = text[i]
    return (c.isalpha() if name else c.isalnum()) or unicodedata.category(c)[0] == "M"


def contains_banned(text: str, banned: list[str], name: bool = False) -> bool:
    """Un des mots interdits est-il dans ce message, ou dans ce pseudo (`name`) ?"""
    text = _plain(text)
    for entry in banned:
        if (found := _pattern(entry)) is None:
            continue
        pattern, left, right, has_letters = found
        if name and sum(c.isalnum() for c in entry) >= _LONG_NAME:
            left = right = False
        pos = 0
        while match := pattern.search(text, pos):
            start, end = match.span()
            if (not (left and _glued(text, start - 1, name)) and not (right and _glued(text, end, name))
                    and (not has_letters or any(c.isalpha() for c in match[0]))):  # « 35 » n'est pas « es »
                return True
            pos = start + 1
    return False
