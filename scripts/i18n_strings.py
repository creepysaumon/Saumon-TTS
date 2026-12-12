"""Liste les textes à traduire (ceux passés à tr() + quelques libellés de données).

    python scripts/i18n_strings.py            -> affiche les textes manquants par langue
    python scripts/i18n_strings.py --json     -> tous les textes, en JSON
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "saumon_tts"
sys.path.insert(0, str(ROOT))

# Textes traduits via une variable ou en dehors d'un appel tr("...").
EXTRA = ["Redémarrer Saumon-TTS maintenant pour changer la langue ?"]


def source_strings() -> list[str]:
    found: dict[str, None] = {}
    for path in sorted(PKG.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr"
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                found[node.args[0].value] = None
    from saumon_tts import commands, gui, styles, voices

    data = [gui.CONSENT_TEXT, gui.CLEAN_LABEL, gui.CLEAN_HELP, gui.CLEAN_NOTE, gui.ENGINE_HELP,
            *gui.ENGINE_LABELS.values(), *gui.ENGINE_SHORT.values()]
    data += list(voices.LANGUAGES.values())
    data += list(commands.PERMISSION_LEVELS.values())
    data += [label for label, _ in gui.COMPUTE_CHOICES]
    data += [s.label for s in styles.STYLES.values()]
    for s in data + EXTRA:
        found[s] = None
    return list(found)


if __name__ == "__main__":
    strings = source_strings()
    if "--json" in sys.argv:
        print(json.dumps(strings, ensure_ascii=False, indent=1))
    else:
        from saumon_tts.i18n import UI_LANGUAGES, load_catalog

        for code in UI_LANGUAGES:
            if code == "fr":
                continue
            cat = load_catalog(code)
            missing = [s for s in strings if s not in cat]
            print(f"{code}: {len(strings) - len(missing)}/{len(strings)}")
            for s in missing:
                print("   ", s)
