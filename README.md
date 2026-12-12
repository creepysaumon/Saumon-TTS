# Saumon-TTS

Logiciel de TTS (synthèse vocale) IA pour Twitch, Kick, YouTube et TikTok, qui tourne **entièrement sur ton ordinateur** (Windows, macOS ou Linux) :

1. **Clone une voix** à partir d'un ou plusieurs fichiers audio ou vidéo (mp3, wav, flac, ogg, opus, m4a, aac, wma, mp4, mkv, webm...).
2. **Utilise ces voix en TTS** (onglet *Tester*).
3. **Surveille ton chat Twitch, Kick, YouTube et/ou TikTok** (plusieurs à la fois pour un multi-live) et lit à voix haute les messages qui commencent par la commande choisie (`!tts` par défaut).

Deux moteurs de clonage open-source, **au choix pour chaque voix** (bouton **Changer de moteur** de l'onglet *Voix*) :
- **Classique** (par défaut) : **XTTS-v2** de Coqui, le moteur des versions 0.1 à 0.2. C'est le plus **fidèle au timbre** de la voix. 17 langues.
- **Expressif** : **Chatterbox Multilingual V3** ([Resemble AI](https://github.com/resemble-ai/chatterbox), licence MIT), 23 langues. Il reprend mieux **les intonations, le rythme et l'énergie** des extraits et joue les émotions plus fort, mais certaines voix (voix de dessin animé, timbre très typé) lui ressemblent moins.

Avec les deux moteurs, les émotions (`(angry)`, `(sad)`...) sont jouées par le modèle avec la voix clonée, sans effet sonore plaqué dessus.

🌐 **Interface en 10 langues** : français, English, 中文（简体）, हिन्दी, Español, العربية, বাংলা, Português, Bahasa Indonesia, اردو (voir *Langues* plus bas).

> ⚠️ **Consentement obligatoire.** Ne clone que des voix de personnes qui ont donné leur accord (ta propre voix, un ami d'accord, un comédien sous contrat...). Imiter la voix de quelqu'un sans son accord peut être illégal (droit à l'image et à la voix, usurpation d'identité) et est interdit par les règles de Twitch. L'application demande de confirmer ce consentement à chaque création de voix.

> ⚖️ **Licences.** Le moteur classique (XTTS-v2) est sous [Coqui Public Model License](https://coqui.ai/cpml) : usage **non commercial** uniquement, licence à accepter dans l'application. Le moteur expressif (Chatterbox) est sous [licence MIT](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE). Les extraits d'acteurs qui guident les émotions viennent de la base française Oréau (CC BY 4.0, voir `saumon_tts/assets/emotions/CREDITS.md`).

## Téléchargement

Prends la dernière version sur la page [Releases](https://github.com/creepysaumon/Saumon-TTS/releases/latest) :
`Saumon-TTS-vX.Y.Z-windows.zip` pour Windows, `Saumon-TTS-vX.Y.Z-macos-linux.tar.gz` pour macOS et Linux. Décompresse-le où tu veux, puis suis l'installation ci-dessous.

## Installation (Windows)

**Rien à installer avant** : Python est embarqué dans l'application. `install.bat` télécharge un Python portable officiel (python.org, 3.11, ou 3.12 pour les cartes AMD) dans le sous-dossier `python\` du logiciel. Rien n'est installé sur le système et le Python éventuellement déjà présent sur ton PC n'est pas touché. Supprimer le dossier Saumon-TTS suffit à tout désinstaller.

Recommandé : une **carte graphique** avec 4 Go de VRAM ou plus et un pilote récent. Sans GPU, ça marche sur le processeur, mais un message prend plusieurs secondes, voire dizaines de secondes, à générer. Prévois environ 6 Go d'espace disque (Python, PyTorch et le modèle).

`install.bat` détecte ta carte et installe la bonne version de PyTorch :

| Carte | Accélération | Remarques |
|---|---|---|
| NVIDIA GeForce / RTX | CUDA 12.8 | |
| AMD Radeon RX 7700 à 7900, RX 9060 / 9070, PRO W7700 à W7900, AI PRO R9700 | ROCm 7.2.1 | Windows 11, pilote AMD Adrenalin 26.2.2 ou plus récent. Les autres Radeon (RX 6000, RX 7600, puces intégrées aux Ryzen) ne sont pas prises en charge par PyTorch sous Windows : calcul sur le processeur. |
| Intel Arc (A, B) et puces Core Ultra | XPU | Pilote Intel Graphics récent (32.0.101.6739 ou plus). |
| Autre / aucune | processeur | lent |

Pour forcer un choix, lance dans une invite de commandes `set SAUMON_TORCH=cpu` (ou `cuda`, `rocm`, `xpu`) puis `install.bat`.

1. Double-clique sur **`install.bat`** (une seule fois). Il télécharge Python portable, puis PyTorch (version adaptée à ta carte graphique), puis les dépendances.
2. Double-clique sur **`lancer.bat`** pour ouvrir l'application (sans fenêtre de console). `lancer-debug.bat` fait la même chose avec une console visible, pratique pour voir une erreur.
3. Au premier lancement, le modèle (~3,2 Go) est téléchargé dans `data/models/`.

## Installation (macOS et Linux)

Même principe : Python portable embarqué dans `python/`, rien à installer avant.

1. Ouvre un terminal dans le dossier Saumon-TTS et lance `bash install.sh` (une seule fois).
2. Lance l'application :
   - **macOS** : double-clique sur **Saumon-TTS.app** (créée par l'installation, avec l'icône ; tu peux la glisser dans le Dock), ou `./lancer.sh`.
   - **Linux** : `./lancer.sh`, ou copie `Saumon-TTS.desktop` dans `~/.local/share/applications/` pour l'avoir dans le menu.

Configurations prises en charge :
- **macOS** : Mac Apple Silicon (M1 ou plus récent) sous macOS 14 ou plus, avec accélération par le GPU Apple (Metal). Les opérations que Metal ne sait pas faire passent automatiquement sur le processeur. Les Mac Intel ne sont pas pris en charge (PyTorch n'y est plus publié).
- **Linux** : x86_64 ou ARM64 récent. `install.sh` installe PyTorch pour ta carte : NVIDIA (CUDA 12.8), AMD Radeon (ROCm 6.4 ; ton compte doit être dans les groupes `render` et `video`), Intel Arc (XPU), sinon processeur. `SAUMON_TORCH=cpu bash install.sh` (ou `cuda`, `rocm`, `xpu`) force le choix. Pour certaines Radeon RX 6000 non officielles (6700, 6600), lance l'appli avec `HSA_OVERRIDE_GFX_VERSION=10.3.0 ./lancer.sh`. Deux bibliothèques système sont nécessaires, `install.sh` te prévient si elles manquent :
  - Debian/Ubuntu : `sudo apt install libportaudio2 libxcb-cursor0`
  - Fedora : `sudo dnf install portaudio xcb-util-cursor`
  - Arch : `sudo pacman -S portaudio xcb-util-cursor`

## Sauvegarder ta personnalisation

Tout ce que tu as personnalisé est dans **un seul dossier, `config/`**, à l'intérieur du dossier Saumon-TTS :

- `config/config.json` : tes réglages (chaînes, commande, permissions, volume, langue...) ;
- `config/voices/` : tes voix, avec leurs extraits d'émotion ;
- `config/sounds/` : tes propres bruitages.

- **Sauvegarder** : ferme Saumon-TTS et copie le dossier `config/` où tu veux (clé USB, cloud...). Le bouton **📂 Ouvrir le dossier config** de l'onglet *Paramètres* l'ouvre directement.
- **Restaurer** (ou passer sur un autre PC) : installe Saumon-TTS, ferme-le, puis remets ton dossier `config/` à la place de celui du dossier Saumon-TTS.

Le modèle (`data/models/`, ~3,2 Go) n'a pas besoin d'être sauvegardé : il se retélécharge tout seul.

Si tu viens de la version 0.2.0 ou d'avant, tes réglages (`config.json`), tes voix (`data/voices/`) et tes sons (`data/sounds/`) sont déplacés automatiquement dans `config/` au premier lancement. Rien n'est écrasé : si un fichier du même nom existe déjà dans `config/`, l'ancien reste à sa place.

## Mise à jour

Ta personnalisation (dossier `config/`) et le modèle (dossier `data/`) sont conservés, ainsi que le Python embarqué.

- **Depuis l'application** : au démarrage, Saumon-TTS regarde sur GitHub s'il existe une nouvelle version et l'indique en bas à droite de la fenêtre (« ⬆ Version X disponible »). Clique dessus, ou sur **Rechercher une mise à jour** (onglet *Paramètres* ou menu *Fichier*). La nouvelle version est téléchargée, vérifiée (empreinte SHA-256) puis installée ; l'application propose ensuite de redémarrer. Si les dépendances ont changé, elle se ferme et relance `install.bat` (sous macOS/Linux : lance `bash install.sh`). La vérification au démarrage se désactive dans *Paramètres*.
- **Sans ouvrir l'application** : ferme Saumon-TTS puis double-clique sur `upgrade.bat` (Windows) ou lance `./upgrade.sh` (macOS/Linux).
- **Depuis la version 0.1.1** (qui n'a pas encore la mise à jour intégrée) : télécharge la nouvelle version sur la page [Releases](https://github.com/creepysaumon/Saumon-TTS/releases/latest), décompresse-la, puis copie le **contenu** du dossier obtenu dans ton dossier Saumon-TTS en acceptant de remplacer les fichiers. Ta personnalisation n'est pas dans l'archive, elle reste en place.

Un dossier cloné avec git se met à jour avec `git pull` (la mise à jour intégrée le refuse pour ne pas écraser ton travail).

## Utilisation

### Créer une voix (onglet *Voix*)
- Clique sur **Nouvelle voix depuis des mp3...**, donne un nom (ex. `Saumon`), choisis la langue parlée et le moteur (Classique conseillé), ajoute un ou plusieurs extraits, coche la case de consentement.
- **Changer de moteur** passe la voix sélectionnée sur l'autre moteur, sans rien recréer : compare les deux et garde celui qui ressemble le plus. La colonne *Moteur* indique celui de chaque voix. Chaque modèle se télécharge la première fois qu'une voix l'utilise (~1,8 Go pour le classique, ~3,2 Go pour l'expressif).
- Formats acceptés : à peu près tout. Les formats audio (mp3, wav, flac, ogg, opus, m4a, aac, wma, aiff...) et la piste son des vidéos (mp4, mkv, mov, webm, avi...) sont lus grâce à un ffmpeg embarqué : rien à installer. Tu peux aussi glisser-déposer les fichiers dans la fenêtre.
- Conseils pour une bonne ressemblance : **15 à 60 s** de parole claire au total, une seule personne, sans musique ni bruit de fond. Plusieurs extraits différents aident.
- La première voix créée devient la voix par défaut (modifiable avec **Définir par défaut**).

### Tester (onglet *Tester*)
- Choisis une voix, écris un texte, clique **Lire**.
- Le champ *Simulation du chat* permet de tester la commande exactement comme dans le chat, ex. `!tts saumon: salut`.

### Chat (onglet *Chat*)
- Remplis **une ou plusieurs plateformes** et clique **Se connecter au chat** : toutes les chaînes remplies sont connectées en même temps (multi-live, par exemple Twitch + TikTok). Laisse vides celles que tu n'utilises pas.
- Tous les messages arrivent dans **la même file d'attente** : les voix sont lues une par une, dans l'ordre, jamais en même temps.
- **Aucun mot de passe ni token n'est nécessaire** : l'application lit les chats en lecture seule, comme un spectateur non connecté. Elle n'écrit jamais dans ton chat.

| Plateforme | Ce qu'il faut entrer | Remarques |
|---|---|---|
| Twitch | nom de ta chaîne | connexion officielle anonyme, la plus fiable |
| Kick | nom de ta chaîne (ou son lien) | même accès que la page kick.com, peut casser si Kick change son site |
| YouTube | `@ta_chaîne`, le lien de ta chaîne ou le lien du live | même accès que la fenêtre « chat en direct » de youtube.com, sans clé d'API ; trouve tout seul le live en cours ; quelques secondes de décalage |
| TikTok | `@ton_pseudo` | bibliothèque non officielle [TikTokLive](https://github.com/isaackogan/TikTokLive) ; TikTok change souvent, une mise à jour de l'appli peut être nécessaire |
| Instagram | — | impossible pour l'instant : Instagram ne laisse pas les applis lire le chat d'un live (seulement les comptes pro via une appli Meta validée) |

Les rôles sont reconnus partout pour les permissions et `!ttsskip` : streamer, modérateurs (Twitch, Kick, YouTube, TikTok), VIP/OG (Twitch, Kick), abonnés et membres (Twitch, Kick, YouTube, TikTok). Le délai entre deux messages d'un même viewer est compté par plateforme.
- Boutons : **Pause**, **Passer** (coupe le message en cours), **Vider la file**, et la case **TTS activé**.

### Syntaxe dans le chat
| Message | Effet |
|---|---|
| `!tts Salut tout le monde` | lu avec la voix par défaut |
| `!tts saumon: Salut tout le monde` | lu avec la voix « Saumon » |
| `!tts voix inconnue: texte` | voix inexistante : tout le texte est lu avec la voix par défaut |
| `!ttsskip` | (modos et toi) coupe le message en cours |

Le nom de voix ne tient pas compte des majuscules ni des accents.

### Variations de voix
Des variations entre parenthèses, au début ou n'importe où dans le message. Chacune change la voix pour la suite du message, `(normal)` remet la voix normale :

| Message | Effet |
|---|---|
| `!tts (angry) Ce que la voix dit énervé` | voix énervée |
| `!tts (fear) Maman j'ai peur` | voix apeurée |
| `!tts saumon: (asmr) chut...` | voix « Saumon » qui chuchote |
| `!tts (fear)(echo) au secours` | variations cumulées (3 au maximum à la fois) |
| `!tts (fear) J'ai peur, j'ai mal au ventre (fart) (angry) Attaque à la bombe ! (fart) (fart) (normal) cela m'a fait du bien` | apeurée, un pet, énervée, deux pets, puis voix normale |

- **Émotions** : `(angry)` énervée, `(fear)` apeurée, `(asmr)` chuchotée, `(happy)` joyeuse, `(sad)` triste, `(surprised)` surprise, `(cry)` en pleurs, `(shout)` qui crie. Les mots français marchent aussi : `(colère)`, `(peur)`, `(chuchote)`, `(joie)`, `(triste)`, `(pleure)`, `(crie)`...
- **Effets** : `(robot)`, `(demon)` voix très grave, `(helium)` voix aiguë, `(radio)` talkie-walkie, `(echo)` cathédrale.
- **Bruitage** : `(fart)` (ou `(pet)`, `(prout)`) joue un vrai pet tiré au hasard parmi 19 enregistrements libres de droits (CC0, voir `saumon_tts/assets/sounds/fart/CREDITS.md`), à peine retouché à chaque fois (hauteur, longueur, parfois deux d'affilée) pour rester naturel. Il se place n'importe où : `!tts (fart)`, `!tts pardon (fart) c'était pas moi`. 5 au maximum par message. Tes propres sons : dépose des fichiers audio dans `config/sounds/fart/`, ils sont tirés au sort avec les autres.
- **Voix et langue** : `(vox:NOMDELAVOIX)` change de voix et `(lang:LANGUE)` change de langue pour la suite du message, ex. `!tts salut (vox:bob) (lang:en) hello everyone`. La langue s'écrit en code ou en toutes lettres (`en`, `anglais`, `english`, `zh`, `chinois`...) parmi les 23 langues du modèle. Une voix ou une langue inconnue est retirée sans être lue. `(normal)` remet la voix normale côté émotions et effets, mais garde la voix et la langue choisies. `(vox:...)` suit le réglage « Les viewers peuvent choisir la voix ».
- Une parenthèse inconnue, ex. `(lol)`, est simplement lue.

**Les émotions sont jouées par le modèle lui-même**, pas ajoutées par-dessus.
- *Moteur classique* : le modèle prend le « ton » d'un extrait où l'émotion est jouée (celui de la voix s'il existe, sinon l'écart entre un acteur ému et le même acteur neutre), en gardant le timbre de la voix. Le rendu est plus discret qu'avec le moteur expressif ; pour une émotion bien marquée, ajoute un extrait de la voix qui la joue (bouton **🎭 Émotions...**).
- *Moteur expressif* : le modèle prolonge un court « extrait-guide » où quelqu'un joue vraiment l'émotion, et en garde le jeu (ton, rythme, énergie) avec le timbre de la voix clonée. Par défaut, ce guide est un acteur de la base française Oréau (voix d'homme ou de femme selon la voix clonée). Pour un rendu encore plus fidèle, ajoute dans l'onglet *Voix* (bouton **🎭 Émotions...**) un extrait de 6 à 15 s où **la même voix** joue cette émotion : c'est alors lui qui sert de guide. Seuls les **effets** (`(robot)`, `(demon)`, `(helium)`, `(radio)`, `(echo)`) transforment le son. Les variations se désactivent dans les *Paramètres*.

### Copie des intonations
Moteur expressif seulement. À la création d'une voix, l'application écoute **tous** les extraits et repère les passages où la personne parle le plus, avec le plus d'intonation. Le modèle s'en sert de guide : la voix clonée reprend sa façon de parler (montées, appuis, rythme), pas seulement son timbre, et varie d'un message à l'autre comme la vraie personne. Si tes extraits sont très expressifs (crié, rieur, chuchoté...), la voix clonée le sera aussi. Le réglage **Intensité des intonations** (*Paramètres*, 0,25 posée à 1 très animée, 0,5 par défaut) dose cet effet. Conseil : donne 30 s à 3 min d'extraits variés, sans musique.

### Manuel des commandes pour ton bot
Dans l'onglet *Twitch*, le bouton **📋 Manuel des commandes pour ton bot...** affiche un résumé de toutes les commandes en une ligne de 500 caractères maximum (la limite du chat Twitch), calculé d'après tes réglages (commande, options activées, voix). Clique sur **Copier** et colle-le dans ton bot (Nightbot, StreamElements...) comme réponse à une commande, par exemple `!ttshelp`. Le texte est dans la langue de l'interface et tu peux le retoucher avant de le copier.

### Paramètres
- Commande TTS (`!tts`) et commande pour passer (`!ttsskip`), variations de voix activées ou non.
- Qui peut utiliser le TTS : tout le monde, abonnés, VIP, modérateurs, ou toi seul.
- Longueur max., délai entre deux messages d'un même viewer, taille max. de la file.
- Lire le pseudo avant le message, ignorer emotes et liens, utilisateurs ignorés (les bots sont ignorés par défaut), mots interdits.
- **Sortie audio** : choisis un périphérique précis, par exemple un câble audio virtuel (VB-Cable) pour l'envoyer à OBS séparément. Sinon, capture simplement la sortie du bureau dans OBS.
- Volume, vitesse, expressivité (température : plus bas = plus stable, plus haut = plus vivant).
- Mise à jour : version installée, recherche d'une nouvelle version, vérification au démarrage (voir *Mise à jour* plus haut).
- Calcul : automatique (le meilleur GPU disponible : NVIDIA, AMD, Intel ou Apple), un GPU précis, ou le processeur. La barre d'état indique l'accélérateur utilisé (ex. « Modèle : prêt sur GPU AMD (ROCm) : Radeon RX 7900 XTX »). Si une opération échoue sur le GPU, la synthèse repasse automatiquement sur le processeur et la barre d'état le signale.

### Langues
- **Langue de l'interface** (Paramètres) : *Automatique* prend la langue de l'ordinateur si elle est disponible, sinon l'anglais. Le changement s'applique au redémarrage (l'application propose de redémarrer). L'arabe et l'ourdou s'affichent de droite à gauche.
- **Langue parlée par une voix** : elle se choisit à la création de la voix (« Langue parlée »). Le moteur expressif parle 23 langues : français, anglais, espagnol, allemand, italien, portugais, polonais, turc, russe, néerlandais, arabe, chinois, coréen, japonais, hindi, danois, grec, finnois, hébreu, malais, norvégien, suédois et swahili. Il **ne parle pas** le bengali, l'indonésien ni l'ourdou : l'interface existe dans ces langues, mais la voix ne peut pas les lire correctement (le malais est très proche de l'indonésien ; pour l'ourdou parlé, le hindi est le plus proche, mais il faut écrire en devanagari). Ces 23 langues valent pour le moteur expressif. Le moteur classique en parle 17 (pas le danois, le grec, le finnois, l'hébreu, le malais, le norvégien, le suédois ni le swahili, qu'il lit en anglais).
- Avec « Lire le pseudo avant le message », la phrase « pseudo dit : ... » est dite dans la langue de la voix.
- Pour vérifier les traductions : `python scripts/i18n_strings.py` liste les textes manquants. Les traductions sont dans `saumon_tts/locales/<langue>.json` (texte français → traduction).

## Tests automatiques

Les tests vérifient l'appli sans jouer de son ni télécharger le modèle : la carte son et le modèle de voix sont simulés, et de faux serveurs remplacent Twitch, Kick, YouTube et TikTok.

- **Windows** : double-clique sur `tests.bat`.
- **macOS / Linux** : `./tests.sh`.

Au premier lancement, le script installe `pytest` dans le Python embarqué. Tu peux passer des options à pytest, par exemple `tests.bat -k twitch` pour ne lancer que les tests du chat.

Ce qui est couvert :
- **Commandes du chat** : syntaxe, choix de la voix, permissions par rôle, délai par viewer, emotes, liens, mots interdits, utilisateurs ignorés, commande pour passer.
- **Chat Twitch** : lecture des messages IRC, connexion anonyme, PING/PONG, reconnexion, contre un faux serveur.
- **Chats Kick, YouTube, TikTok** : rôles, emotes, connexion, reconnexion, live terminé, contre de faux serveurs (websocket Kick, pages et API YouTube, bibliothèque TikTokLive simulée).
- **Multi-live** : Twitch + Kick en même temps vers la même file, sans superposition, et plusieurs chats qui ajoutent des messages au même instant.
- **Voix** : lecture de nombreux formats audio et vidéo (m4a, opus, wma, mp4, mkv, webm...), nettoyage des silences, refus sans consentement, audio trop court, suppression.
- **Moteur** : découpage du texte, cache des voix, téléchargement du modèle sans jeton Hugging Face.
- **File de lecture** : ordre, volume, sortie audio, passer, vider, pause, erreurs.
- **Mise à jour** : choix de la bonne archive, vérification SHA-256, remplacement du code sans toucher à config/, data/ ni python/, détection des dépendances modifiées.
- **Dossier config** : déplacement automatique des anciens réglages, voix et sons, sans rien écraser.
- **Interface** : réglages enregistrés, création de voix, onglet Tester, et un scénario complet du chat Twitch jusqu'au son.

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
scripts/             détection de la carte graphique pour install.bat
lancer.bat           lancement Windows (lancer-debug.bat : avec console)
install.sh           installation macOS / Linux
lancer.sh            lancement macOS / Linux
upgrade.bat / .sh    mise à jour vers la dernière version (garde réglages, voix et modèle)
tests.bat / tests.sh tests automatiques
tests/               code des tests
python/              Python portable embarqué (créé par install.bat)
config/              TA PERSONNALISATION, à copier pour la sauvegarder :
  config.json        tes réglages (créé au premier lancement, modifiable à la main)
  voices/            tes voix (un dossier par voix : extraits wav, cache, styles/ = extraits d'émotion)
  sounds/fart/       tes propres bruits de pet (mp3, wav...), en plus de ceux fournis
data/models/         modèle de voix téléchargé (se retélécharge tout seul)
data/saumon-tts.log  journal
saumon_tts/          code source
```

## Antivirus

Saumon-TTS ne contient aucun programme compilé : seulement du code Python lisible et des scripts `.bat` / `.sh` que tu peux ouvrir dans un éditeur de texte. Les téléchargements se font uniquement depuis des sites officiels (python.org, pypi.org, pytorch.org, repo.radeon.com pour AMD, GitHub et Hugging Face pour le modèle), avec `curl.exe` et `tar.exe` fournis par Windows.

Certains antivirus se méfient quand même des scripts qui téléchargent des fichiers. Si le tien bloque un fichier :

1. **Vérifie que ton archive est bien l'originale** : chaque release publie `SHA256SUMS.txt`. Sous Windows, `certutil -hashfile Saumon-TTS-vX.Y.Z-windows.zip SHA256` doit donner la même empreinte. La mise à jour intégrée fait cette vérification toute seule.
2. **Signale le faux positif** à l'éditeur de l'antivirus, avec le lien de la release : [Microsoft Defender](https://www.microsoft.com/wdsi/filesubmission), [Bitdefender](https://www.bitdefender.com/submit), [Avast / AVG](https://www.avast.com/false-positive-file-form.php), [Kaspersky](https://opentip.kaspersky.com/). Une fois l'analyse faite, le fichier est débloqué pour tout le monde.
3. En attendant, ajoute le dossier Saumon-TTS aux exclusions de ton antivirus si tu fais confiance au fichier vérifié à l'étape 1.

## Dépannage
- **« Modèle : prêt sur Processeur » alors que j'ai une carte graphique** : mets à jour le pilote de ta carte (NVIDIA, AMD Adrenalin ou Intel), puis relance `install.bat` (il remplace PyTorch si la carte détectée a changé). Vérifie aussi dans la table plus haut que ta carte est prise en charge.
- **Carte AMD sous Windows, erreur de DLL manquante** : installe le [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe). Désactive aussi Smart App Control s'il bloque ROCm.
- **Fichier audio illisible** : vérifie qu'il se lit dans un lecteur multimédia ; sinon convertis-le en wav (Audacity, par exemple).
- **Rien ne se passe dans le chat** : vérifie l'orthographe de la chaîne, le statut affiché à côté du champ (YouTube et TikTok ne se connectent que pendant un live), la case *TTS activé*, la permission choisie et l'onglet *Journal*.
- **L'application ne s'ouvre pas** : lance `lancer-debug.bat` pour voir le message d'erreur.
- Les détails des erreurs sont dans `data/saumon-tts.log`.
