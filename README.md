# Saumon-TTS

Logiciel de TTS (synthèse vocale) IA pour Twitch, qui tourne **entièrement sur ton ordinateur** (Windows, macOS ou Linux) :

1. **Clone une voix** à partir d'un ou plusieurs fichiers audio ou vidéo (mp3, wav, flac, ogg, opus, m4a, aac, wma, mp4, mkv, webm...).
2. **Utilise ces voix en TTS** (onglet *Tester*).
3. **Surveille ton chat Twitch** et lit à voix haute les messages qui commencent par la commande choisie (`!tts` par défaut).

Le clonage utilise le modèle open-source **XTTS-v2** (Coqui, maintenu par [idiap/coqui-ai-TTS](https://github.com/idiap/coqui-ai-TTS)), qui parle français et 16 autres langues, et n'a besoin que de quelques secondes d'audio.

> ⚠️ **Consentement obligatoire.** Ne clone que des voix de personnes qui ont donné leur accord (ta propre voix, un ami d'accord, un comédien sous contrat...). Imiter la voix de quelqu'un sans son accord peut être illégal (droit à l'image et à la voix, usurpation d'identité) et est interdit par les règles de Twitch. L'application demande de confirmer ce consentement à chaque création de voix.

> ⚖️ **Licence du modèle.** XTTS-v2 est sous [Coqui Public Model License](https://coqui.ai/cpml) : usage **non commercial** uniquement. L'application te demande de l'accepter avant le premier téléchargement.

## Téléchargement

Prends la dernière version sur la page [Releases](https://github.com/creepysaumon/Saumon-TTS/releases/latest) :
`Saumon-TTS-vX.Y.Z-windows.zip` pour Windows, `Saumon-TTS-vX.Y.Z-macos-linux.tar.gz` pour macOS et Linux. Décompresse-le où tu veux, puis suis l'installation ci-dessous.

## Installation (Windows)

**Rien à installer avant** : Python est embarqué dans l'application. `install.bat` télécharge un Python 3.11 portable officiel (python.org) dans le sous-dossier `python\` du logiciel. Rien n'est installé sur le système et le Python éventuellement déjà présent sur ton PC n'est pas touché. Supprimer le dossier Saumon-TTS suffit à tout désinstaller.

Recommandé : une **carte graphique NVIDIA** (4 Go de VRAM ou plus) avec un pilote récent. Sans GPU, ça marche sur le processeur, mais un message prend plusieurs secondes, voire dizaines de secondes, à générer. Prévois environ 6 Go d'espace disque (Python, PyTorch et le modèle).

1. Double-clique sur **`install.bat`** (une seule fois). Il télécharge Python portable, puis PyTorch (version GPU ou CPU selon ta machine), puis les dépendances.
2. Double-clique sur **`lancer.bat`** pour ouvrir l'application (sans fenêtre de console). `lancer-debug.bat` fait la même chose avec une console visible, pratique pour voir une erreur.
3. Au premier lancement, accepte la licence : le modèle (~1,8 Go) est téléchargé dans `data/models/`.

## Installation (macOS et Linux)

Même principe : Python portable embarqué dans `python/`, rien à installer avant.

1. Ouvre un terminal dans le dossier Saumon-TTS et lance `bash install.sh` (une seule fois).
2. Lance l'application :
   - **macOS** : double-clique sur **Saumon-TTS.app** (créée par l'installation, avec l'icône ; tu peux la glisser dans le Dock), ou `./lancer.sh`.
   - **Linux** : `./lancer.sh`, ou copie `Saumon-TTS.desktop` dans `~/.local/share/applications/` pour l'avoir dans le menu.

Configurations prises en charge :
- **macOS** : Mac Apple Silicon (M1 ou plus récent) sous macOS 14 ou plus. Les Mac Intel ne sont pas pris en charge (PyTorch n'y est plus publié). La synthèse tourne sur le processeur : compte quelques secondes par message.
- **Linux** : x86_64 (GPU NVIDIA utilisé s'il y en a un) ou ARM64 récent. Deux bibliothèques système sont nécessaires, `install.sh` te prévient si elles manquent :
  - Debian/Ubuntu : `sudo apt install libportaudio2 libxcb-cursor0`
  - Fedora : `sudo dnf install portaudio xcb-util-cursor`
  - Arch : `sudo pacman -S portaudio xcb-util-cursor`

## Utilisation

### Créer une voix (onglet *Voix*)
- Clique sur **Nouvelle voix depuis des mp3...**, donne un nom (ex. `Saumon`), choisis la langue parlée, ajoute un ou plusieurs extraits, coche la case de consentement.
- Formats acceptés : à peu près tout. Les formats audio (mp3, wav, flac, ogg, opus, m4a, aac, wma, aiff...) et la piste son des vidéos (mp4, mkv, mov, webm, avi...) sont lus grâce à un ffmpeg embarqué : rien à installer. Tu peux aussi glisser-déposer les fichiers dans la fenêtre.
- Conseils pour une bonne ressemblance : **15 à 60 s** de parole claire au total, une seule personne, sans musique ni bruit de fond. Plusieurs extraits différents aident.
- La première voix créée devient la voix par défaut (modifiable avec **Définir par défaut**).

### Tester (onglet *Tester*)
- Choisis une voix, écris un texte, clique **Lire**.
- Le champ *Simulation du chat* permet de tester la commande exactement comme dans le chat, ex. `!tts saumon: salut`.

### Twitch (onglet *Twitch*)
- Entre **le nom de ta chaîne** et clique **Se connecter au chat**.
- **Aucun mot de passe ni token n'est nécessaire** : l'application lit le chat en mode anonyme (lecture seule), comme un spectateur non connecté. Elle n'écrit jamais dans ton chat.
- Boutons : **Pause**, **Passer** (coupe le message en cours), **Vider la file**, et la case **TTS activé**.

### Syntaxe dans le chat
| Message | Effet |
|---|---|
| `!tts Salut tout le monde` | lu avec la voix par défaut |
| `!tts saumon: Salut tout le monde` | lu avec la voix « Saumon » |
| `!tts voix inconnue: texte` | voix inexistante : tout le texte est lu avec la voix par défaut |
| `!ttsskip` | (modos et toi) coupe le message en cours |

Le nom de voix ne tient pas compte des majuscules ni des accents.

### Paramètres
- Commande TTS (`!tts`) et commande pour passer (`!ttsskip`).
- Qui peut utiliser le TTS : tout le monde, abonnés, VIP, modérateurs, ou toi seul.
- Longueur max., délai entre deux messages d'un même viewer, taille max. de la file.
- Lire le pseudo avant le message, ignorer emotes et liens, utilisateurs ignorés (les bots sont ignorés par défaut), mots interdits.
- **Sortie audio** : choisis un périphérique précis, par exemple un câble audio virtuel (VB-Cable) pour l'envoyer à OBS séparément. Sinon, capture simplement la sortie du bureau dans OBS.
- Volume, vitesse, expressivité (température : plus bas = plus stable, plus haut = plus vivant).
- Calcul : automatique (GPU si dispo), GPU forcé, ou CPU.

## Tests automatiques

199 tests vérifient l'appli sans jouer de son ni télécharger le modèle : la carte son et le modèle XTTS sont simulés, et un faux serveur Twitch remplace le vrai.

- **Windows** : double-clique sur `tests.bat`.
- **macOS / Linux** : `./tests.sh`.

Au premier lancement, le script installe `pytest` dans le Python embarqué. Tu peux passer des options à pytest, par exemple `tests.bat -k twitch` pour ne lancer que les tests du chat.

Ce qui est couvert :
- **Commandes du chat** : syntaxe, choix de la voix, permissions par rôle, délai par viewer, emotes, liens, mots interdits, utilisateurs ignorés, commande pour passer.
- **Chat Twitch** : lecture des messages IRC, connexion anonyme, PING/PONG, reconnexion, contre un faux serveur.
- **Voix** : lecture de nombreux formats audio et vidéo (m4a, opus, wma, mp4, mkv, webm...), nettoyage des silences, refus sans consentement, audio trop court, suppression.
- **Moteur** : découpage du texte, cache des voix, téléchargement du modèle sans jeton Hugging Face.
- **File de lecture** : ordre, volume, sortie audio, passer, vider, pause, erreurs.
- **Interface** : réglages enregistrés, création de voix, onglet Tester, licence, et un scénario complet du chat Twitch jusqu'au son.

Sur GitHub, les tests tournent aussi automatiquement sur Windows, macOS et Linux à chaque push sur `main` et à chaque pull request (onglet *Actions*).

## Publier une version

1. Mets à jour `__version__` dans `saumon_tts/__init__.py` (par exemple `0.2.0`) et pousse ce changement.
2. Crée et pousse le tag correspondant :
   ```
   git tag v0.2.0
   git push origin v0.2.0
   ```
3. GitHub relance les tests sur les 3 systèmes, construit les paquets Windows et macOS/Linux, puis crée la Release avec les fichiers à télécharger. Si le tag ne correspond pas à `__version__`, rien n'est publié.

## Fichiers

```
main.py              point d'entrée
install.bat          installation Windows (Python portable + dépendances)
lancer.bat           lancement Windows (lancer-debug.bat : avec console)
install.sh           installation macOS / Linux
lancer.sh            lancement macOS / Linux
tests.bat / tests.sh tests automatiques
tests/               code des tests
python/              Python portable embarqué (créé par install.bat)
config.json          tes réglages (créé au premier lancement, modifiable à la main)
data/voices/         tes voix (un dossier par voix : extraits wav + cache)
data/models/         modèle XTTS-v2 téléchargé
data/saumon-tts.log  journal
saumon_tts/          code source
```

## Dépannage
- **« Modèle : prêt sur CPU » alors que j'ai une carte NVIDIA** : mets à jour le pilote NVIDIA, supprime le dossier `python` et relance `install.bat`.
- **Fichier audio illisible** : vérifie qu'il se lit dans un lecteur multimédia ; sinon convertis-le en wav (Audacity, par exemple).
- **Rien ne se passe dans le chat** : vérifie l'orthographe de la chaîne, le statut affiché sous le champ, la case *TTS activé*, la permission choisie et l'onglet *Journal*.
- **L'application ne s'ouvre pas** : lance `lancer-debug.bat` pour voir le message d'erreur.
- Les détails des erreurs sont dans `data/saumon-tts.log`.
