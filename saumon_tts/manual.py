"""Manuel des commandes, en une ligne de 500 caractères maximum (limite du chat Twitch),
à coller dans le bot du streamer (Nightbot, StreamElements...) comme réponse à une commande."""

from __future__ import annotations

from . import styles
from .i18n import tr

MAX_CHARS = 500
SEPARATOR = " | "


def build_manual(cfg: dict, voice_names: list[str], limit: int = MAX_CHARS) -> str:
    """Texte généré d'après les réglages actuels (commande, options activées, voix).

    Si c'est trop long, on retire d'abord les parties les moins utiles, puis on coupe.
    """
    t = cfg["tts"]
    cmd = t.get("command", "!tts").strip() or "!tts"
    msg = tr("ton message")
    example_voice = (voice_names[0] if voice_names else tr("nomdelavoix")).lower()
    allow_choice = t.get("allow_voice_choice", True)
    allow_styles = t.get("allow_styles", True)

    # (priorité, texte) : plus la priorité est petite, plus la partie est gardée longtemps.
    parts: list[tuple[int, str]] = [(0, tr("TTS : {example}", example=f"{cmd} {msg}"))]
    if allow_choice:
        parts.append((1, tr("Choisir la voix : {example}", example=f"{cmd} {example_voice}: {msg}")))
        if voice_names:
            parts.append((6, tr("Voix : {list}", list=", ".join(voice_names))))
    if allow_styles:
        emotions = " ".join(f"({s.key})" for s in styles.STYLES.values() if s.emotion)
        effects = " ".join(f"({s.key})" for s in styles.STYLES.values() if not s.emotion)
        parts.append((0, tr("Émotions : {list}", list=emotions)))
        parts.append((2, tr("Effets : {list}", list=effects)))
        parts.append((0, tr("Pet : {sound}", sound="(fart)")))
        parts.append((0, tr("Rot : {sound}", sound="(burp)")))
        if allow_choice:
            parts.append((3, tr("Changer en cours de message : {voice} {lang}",
                                voice=f"(vox:{example_voice})", lang="(lang:en)")))
        else:
            parts.append((3, tr("Changer de langue en cours de message : {lang}", lang="(lang:en)")))
        parts.append((1, tr("{normal} = voix normale", normal="(normal)")))
        parts.append((5, tr("Exemple : {example}",
                            example=f"{cmd} (fear) {tr('au secours')} (fart) (normal) {tr('ouf')}")))
    skip = t.get("skip_command", "").strip()
    if skip:
        parts.append((4, tr("Modos : {command} coupe la lecture", command=skip)))

    def join(items):
        return SEPARATOR.join(text for _, text in items)

    kept = list(parts)
    while len(join(kept)) > limit and len(kept) > 1:
        worst = max(range(len(kept)), key=lambda i: (kept[i][0], i))
        kept.pop(worst)
    text = join(kept)
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text
