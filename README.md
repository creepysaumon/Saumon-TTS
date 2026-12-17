# Saumon-TTS

Logiciel de TTS (synthèse vocale) IA pour Twitch, Kick, YouTube et TikTok, qui tourne **entièrement sur ton ordinateur** (Windows, macOS ou Linux) :

1. **Clone une voix** à partir d'un ou plusieurs fichiers audio ou vidéo (mp3, wav, flac, ogg, opus, m4a, aac, wma, mp4, mkv, webm...).
2. **Utilise ces voix en TTS** (onglet *Tester*).
3. **Surveille ton chat Twitch, Kick, YouTube et/ou TikTok** (plusieurs à la fois pour un multi-live) et lit à voix haute les messages qui commencent par la commande choisie (`!tts` par défaut).

Trois moteurs de clonage open-source, **au choix pour chaque voix** (colonne **Moteur** de l'onglet *Voix*) :
- **Léger** (par défaut) : **Qwen3-TTS 0.6B** ([Qwen](https://github.com/QwenLM/Qwen3-TTS), licence Apache 2.0), en version compressée, 10 langues. C'est le moins gourmand en mémoire graphique, pour en laisser au jeu et au stream. Il ne joue une émotion que si la voix a un extrait de cette émotion.
- **Expressif** : **VoxCPM2** ([OpenBMB](https://github.com/OpenBMB/VoxCPM), licence Apache 2.0), 23 langues. Il joue les émotions à la demande en gardant le timbre de la voix, et demande 1 à 2 Go de mémoire libre sur la carte graphique.
- **Classique** : **XTTS-v2** de Coqui, le moteur des versions 0.1 à 0.2. 17 langues, parfois plus fidèle à certaines voix.

Avec les moteurs Expressif et Classique, les émotions (`(angry)`, `(sad)`...) sont jouées par le modèle avec la voix clonée, sans effet sonore plaqué dessus.

🌐 **Interface en 10 langues** : français, English, 中文（简体）, हिन्दी, Español, العربية, বাংলা, Português, Bahasa Indonesia, اردو (voir *Langues* plus bas).

> ⚠️ **Consentement obligatoire.** Ne clone que des voix de personnes qui ont donné leur accord (ta propre voix, un ami d'accord, un comédien sous contrat...). Imiter la voix de quelqu'un sans son accord peut être illégal (droit à l'image et à la voix, usurpation d'identité) et est interdit par les règles de Twitch. L'application demande de confirmer ce consentement à chaque création de voix.

> ⚖️ **Licences.** Le moteur classique (XTTS-v2) est sous [Coqui Public Model License](https://coqui.ai/cpml) : usage **non commercial** uniquement, licence à accepter dans l'application. Les moteurs léger (Qwen3-TTS) et expressif (VoxCPM2) sont sous licence Apache 2.0. Le léger tourne dans [llama.cpp](https://github.com/ggml-org/llama.cpp) (licence MIT). Les extraits d'acteurs qui guident les émotions du moteur classique viennent de la base française Oréau (CC BY 4.0, voir `saumon_tts/assets/emotions/CREDITS.md`).

## Téléchargement

Prends la dernière version sur la page [Releases](https://github.com/creepysaumon/Saumon-TTS/releases/latest) :

- **Windows** : `Saumon-TTS-Setup.exe`. Le fichier `-windows.zip` sert seulement à la mise à jour intégrée, tu n'en as pas besoin.
- **macOS et Linux** : `Saumon-TTS-vX.Y.Z-macos-linux.tar.gz`, à décompresser où tu veux.

## Installation (Windows)

1. Lance **`Saumon-TTS-Setup.exe`** et suis les étapes. Pas besoin des droits administrateur. L'installateur télécharge PyTorch (version adaptée à ta carte graphique) et les autres composants : 2 à 4 Go, une seule fois.
2. Ouvre l'application avec le raccourci **Saumon-TTS** (Bureau, menu Démarrer ou dossier de l'application).
3. Au premier lancement, le modèle du moteur utilisé est téléchargé dans `data/models/` (~1,1 Go pour le léger, ~1,8 Go pour le classique, ~5 Go pour l'expressif).

Windows peut afficher « Windows a protégé votre ordinateur » : le programme n'est pas signé. Vérifie que tu l'as bien pris sur la page Releases, puis clique sur **Informations complémentaires**, **Exécuter quand même**. Le code de l'installateur est [ici](installateur/Saumon-TTS.iss).

**Rien à installer avant** : Python est fourni, dans le sous-dossier `python\` du logiciel. Celui de ton PC, s'il y en a un, n'est pas touché. Pour désinstaller : *Paramètres Windows > Applications*. Tes réglages et tes voix sont gardés, sauf si tu demandes de les supprimer.

Recommandé : une **carte graphique** et un pilote récent : avec environ 1 Go de mémoire libre pour le moteur léger ou le classique, 1 à 2 Go pour l'expressif. Le léger et l'expressif utilisent aussi le processeur pendant qu'ils préparent une phrase, et l'expressif garde une partie de son modèle dans la mémoire du PC. Pour streamer en jouant, prends le léger, et garde le même moteur pour toutes tes voix : chaque moteur utilisé occupe sa propre mémoire. Les GPU Intel servent aux moteurs léger et classique : l'expressif y tourne sur le processeur. Sans GPU, ça marche sur le processeur, mais un message prend plusieurs secondes, voire dizaines de secondes, à générer. Prévois environ 8 Go d'espace disque pour Python, PyTorch et le modèle léger ou classique, et 5 Go de plus pour l'expressif.

L'installateur détecte ta carte et installe la bonne version de PyTorch :

| Carte | Accélération | Remarques |
|---|---|---|
| NVIDIA GeForce / RTX | CUDA 12.8 | |
| AMD Radeon RX 7700 à 7900, RX 9060 / 9070, PRO W7700 à W7900, AI PRO R9700 | ROCm 7.2.1 | Windows 11, pilote AMD Adrenalin 26.2.2 ou plus récent. Les autres Radeon (RX 6000, RX 7600, puces intégrées aux Ryzen) ne sont pas prises en charge par PyTorch sous Windows : calcul sur le processeur. |
| Intel Arc (A, B) et puces Core Ultra | XPU | Pilote Intel Graphics récent (32.0.101.6739 ou plus). |
| Autre / aucune | processeur | lent |

Pour forcer un choix, ouvre une invite de commandes dans le dossier du téléchargement et tape `set SAUMON_TORCH=cpu` (ou `cuda`, `rocm`, `xpu`), puis `Saumon-TTS-Setup.exe`.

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

Les modèles (`data/models/`) n'ont pas besoin d'être sauvegardés : ils se retéléchargent tout seuls.

Si tu viens de la version 0.2.0 ou d'avant, tes réglages (`config.json`), tes voix (`data/voices/`) et tes sons (`data/sounds/`) sont déplacés automatiquement dans `config/` au premier lancement. Rien n'est écrasé : si un fichier du même nom existe déjà dans `config/`, l'ancien reste à sa place.

## Mise à jour

Ta personnalisation (dossier `config/`) et le modèle (dossier `data/`) sont conservés, ainsi que le Python embarqué.

- **Depuis l'application** : au démarrage, Saumon-TTS regarde sur GitHub s'il existe une nouvelle version. Si oui, une fenêtre s'ouvre avec la version et ses nouveautés : **Mettre à jour maintenant**, **Plus tard** (elle reviendra au prochain lancement) ou **Ignorer cette version** (plus de fenêtre au lancement jusqu'à la version suivante). Dans tous les cas, la nouvelle version reste indiquée en bas à droite de la fenêtre (« ⬆ Version X disponible ») : clique dessus, ou sur **Rechercher une mise à jour** (onglet *Paramètres* ou menu *Fichier*), pour la retrouver. Sans Internet, rien ne s'affiche. La vérification ne demande aucun compte : GitHub voit seulement qu'une copie de Saumon-TTS (et sa version) demande la dernière version. La nouvelle version est téléchargée, vérifiée (empreinte SHA-256) puis installée ; l'application propose ensuite de redémarrer. Si la mise à jour est coupée en route (panne de courant, PC éteint), elle se termine toute seule au lancement suivant. Si les dépendances ont changé, l'application se ferme, les installe et se relance (sous macOS/Linux : lance `bash install.sh`). La vérification au démarrage se désactive dans *Paramètres*.
- **Sans ouvrir l'application** : ferme Saumon-TTS, puis lance le nouveau `Saumon-TTS-Setup.exe` en choisissant ton dossier Saumon-TTS actuel (Windows), ou `./upgrade.sh` (macOS/Linux).
- **Depuis la version 0.4.0 ou plus ancienne, sous Windows** : les fichiers `.bat` disparaissent au premier lancement. Ouvre l'application avec le raccourci **Saumon-TTS** du dossier.
- **Depuis la version 0.1.1** (qui n'a pas encore la mise à jour intégrée) : télécharge la nouvelle version sur la page [Releases](https://github.com/creepysaumon/Saumon-TTS/releases/latest), décompresse-la, puis copie le **contenu** du dossier obtenu dans ton dossier Saumon-TTS en acceptant de remplacer les fichiers. Ta personnalisation n'est pas dans l'archive, elle reste en place.

## Utilisation

### Créer une voix (onglet *Voix*)
- Clique sur **Nouvelle voix depuis des mp3...**, donne un nom (ex. `Saumon`), choisis la langue parlée et le moteur (Léger conseillé), ajoute un ou plusieurs extraits, coche la case de consentement.
- Dans la liste des voix, la colonne **Moteur** permet de changer le moteur de chaque voix, sans rien recréer : compare-les et garde celui qui te convient le mieux. Les nouvelles voix sont en Léger, tes anciennes voix gardent leur moteur. Chaque modèle se télécharge la première fois qu'une voix l'utilise (~1,1 Go pour le léger, ~1,8 Go pour le classique, ~5 Go pour l'expressif).
- Formats acceptés : à peu près tout. Les formats audio (mp3, wav, flac, ogg, opus, m4a, aac, wma, aiff...) et la piste son des vidéos (mp4, mkv, mov, webm, avi...) sont lus grâce à un ffmpeg embarqué : rien à installer. Tu peux aussi glisser-déposer les fichiers dans la fenêtre.
- Conseils pour une bonne ressemblance : au moins **15 s** de parole claire au total, idéalement 60 s ou plus, une seule personne. Plusieurs extraits différents aident.
- La première voix créée devient la voix par défaut (modifiable avec **Définir par défaut**).

### Musique et bruit de fond
- À la création d'une voix et à l'ajout d'un extrait d'émotion, la case **Nettoyer les extraits** (cochée par défaut) garde la voix et retire la musique et le bruit de fond. Un extrait déjà propre n'est pas modifié. L'outil de nettoyage (~320 Mo) se télécharge la première fois.
- **Tes voix existantes sont nettoyées toutes seules**, une seule fois, au premier lancement de la version 0.3.2. Tu peux continuer à t'en servir pendant ce temps.
- Les extraits d'avant nettoyage sont gardés dans le dossier de la voix. **Remettre les originaux** (onglet *Voix*) annule le nettoyage, **Nettoyer les extraits** le refait.
- Deux personnes qui parlent en même temps ne sont pas séparées : choisis des passages où la personne parle seule.

### Tester (onglet *Tester*)
- Choisis une voix, écris un texte, clique **Lire**.
- **Exporter en MP3...** enregistre ce texte dans un fichier MP3, sans le jouer. Vitesse, émotions, effets et bruitages sont les mêmes qu'à la lecture ; le volume des *Paramètres* ne s'applique pas. Le texte est dit à nouveau pour l'export : l'intonation peut varier un peu par rapport à ce que tu viens d'entendre. Les messages du chat attendent la fin de la fabrication.
- Le champ *Simulation du chat* permet de tester la commande exactement comme dans le chat, ex. `!tts saumon: salut`.

### Chat (onglet *Chat*)
- Remplis **une ou plusieurs plateformes** et clique **Se connecter au chat** : toutes les chaînes remplies sont connectées en même temps (multi-live, par exemple Twitch + TikTok). Laisse vides celles que tu n'utilises pas.
- Tous les messages arrivent dans **la même file d'attente** : les voix sont lues une par une, dans l'ordre, jamais en même temps.
- **Au lancement**, Saumon-TTS se connecte tout seul à chaque plateforme dont la chaîne est remplie. Décoche **Se connecter au démarrage** si tu préfères le faire à la main.
- **Aucun mot de passe ni token n'est nécessaire** : l'application lit les chats en lecture seule, comme un spectateur non connecté. Elle n'écrit jamais dans ton chat.

| Plateforme | Ce qu'il faut entrer | Remarques |
|---|---|---|
| Twitch | nom de ta chaîne | connexion officielle anonyme, la plus fiable |
| Kick | nom de ta chaîne (ou son lien) | même accès que la page kick.com, peut casser si Kick change son site |
| YouTube | `@ta_chaîne`, le lien de ta chaîne ou le lien du live | même accès que la fenêtre « chat en direct » de youtube.com, sans clé d'API ; trouve tout seul le live en cours ; quelques secondes de décalage |
| TikTok | `@ton_pseudo` | bibliothèque non officielle [TikTokLive](https://github.com/isaackogan/TikTokLive) ; TikTok change souvent, une mise à jour de l'appli peut être nécessaire |
| Instagram | — | impossible pour l'instant : Instagram ne laisse pas les applis lire le chat d'un live (seulement les comptes pro via une appli Meta validée) |

Les rôles sont reconnus partout pour les permissions et `!ttsskip` : streamer, modérateurs (Twitch, Kick, YouTube, TikTok), VIP/OG (Twitch, Kick), abonnés et membres (Twitch, Kick, YouTube, TikTok). Le délai entre deux messages d'un même viewer est compté par plateforme.
- Boutons : **Pause**, **Passer** (coupe le message en cours, ou abandonne celui qui se prépare), **Vider la file**, et la case **TTS activé**.

### Syntaxe dans le chat
| Message | Effet |
|---|---|
| `!tts Salut tout le monde` | lu avec la voix par défaut |
| `!tts saumon: Salut tout le monde` | lu avec la voix « Saumon » |
| `!tts voix inconnue: texte` | voix inexistante : tout le texte est lu avec la voix par défaut |
| `!ttsskip` | (modos et toi) passe le message en cours : celui qu'on entend, ou celui qui se prépare si rien ne joue |

Le nom de voix ne tient pas compte des majuscules ni des accents. Il peut être écrit dans n'importe quel alphabet (`!tts Саша: ...`).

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
- **Pet** : `(fart)` (ou `(pet)`, `(prout)`) joue un vrai pet tiré au hasard parmi 19 sons libres de droits (CC0, voir `saumon_tts/assets/sounds/fart/CREDITS.md`), à peine retouché à chaque fois (hauteur, volume, longueur) pour rester naturel. Un même enregistrement ne revient pas avant longtemps. Un pet seul est parfois double, très rarement triple. Son volume suit celui de la voix, et le réglage de vitesse ne le déforme pas. Il se place n'importe où : `!tts (fart)`, `!tts pardon (fart) c'était pas moi`. 5 bruitages au maximum par message, pets et rots confondus. Tes propres sons : dépose des fichiers audio dans `config/sounds/fart/`, ils sont tirés au sort avec les autres.
- **Rot** : `(burp)` (ou `(belch)`, `(rot)`, `(roter)`) joue un vrai rot parmi 37 enregistrements libres de droits (CC0, voir `saumon_tts/assets/sounds/burp/CREDITS.md`). Il suit les mêmes règles que le pet et se place aussi n'importe où : `!tts (burp)`, `!tts Bonjour (burp) excusez-moi`, `!tts (fart) (burp) je me sens mieux`. Un rot en entraîne parfois un deuxième, rarement un troisième. Tes propres sons : `config/sounds/burp/`.
- Les émotions ne changent pas les bruitages ; les effets comme `(echo)`, si.
- **Voix et langue** : `(vox:NOMDELAVOIX)` change de voix et `(lang:LANGUE)` change de langue pour la suite du message, ex. `!tts salut (vox:bob) (lang:en) hello everyone`. La langue s'écrit en code ou en toutes lettres (`en`, `anglais`, `english`, `zh`, `chinois`...) parmi les langues du moteur de la voix (voir *Langues* plus bas). Une voix ou une langue inconnue est retirée sans être lue. `(normal)` remet la voix normale côté émotions et effets, mais garde la voix et la langue choisies. `(vox:...)` suit le réglage « Les viewers peuvent choisir la voix ».
- Une parenthèse inconnue, ex. `(lol)`, est simplement lue.

**Les émotions sont jouées par le modèle lui-même**, pas ajoutées par-dessus.
- *Moteur léger* : il joue une émotion seulement si la voix a un extrait de cette émotion, sinon il garde la voix normale.
- *Moteur classique* : le rendu est plus discret. Sans extrait d'émotion de ta voix, il s'inspire du ton d'un acteur.
- *Moteur expressif* : l'émotion est plus marquée, avec le timbre de la voix.

Pour un rendu plus personnel, avec les trois moteurs, ajoute dans l'onglet *Voix* (bouton **🎭 Émotions...**) un extrait de 6 à 15 s où **la même voix** joue cette émotion.

Seuls les **effets** (`(robot)`, `(demon)`, `(helium)`, `(radio)`, `(echo)`) transforment le son. Les variations se désactivent dans les *Paramètres*.

### Bien choisir ses extraits
Les moteurs expressif et classique écoutent jusqu'à 60 s de tes extraits. Le léger imite un seul passage de 15 s, le plus posé, pour que la voix ne parte pas dans les aigus. Avec le moteur expressif, l'application écoute **tous** les extraits et choisit le passage de 60 s où la personne parle le plus, avec le plus d'intonation. Si ce passage est très expressif (crié, rieur, chuchoté...), la voix clonée le sera aussi. Conseil : donne 1 à 3 min d'extraits variés.

### Manuel des commandes pour ton bot
Dans l'onglet *Chat*, le bouton **📋 Manuel des commandes pour ton bot...** affiche un résumé de toutes les commandes en une ligne de 500 caractères maximum (la limite du chat Twitch), calculé d'après tes réglages (commande, options activées, voix). Clique sur **Copier** et colle-le dans ton bot (Nightbot, StreamElements...) comme réponse à une commande, par exemple `!ttshelp`. Le texte est dans la langue de l'interface et tu peux le retoucher avant de le copier.

### Paramètres
- Commande TTS (`!tts`) et commande pour passer (`!ttsskip`), variations de voix activées ou non.
- Qui peut utiliser le TTS : tout le monde, abonnés, VIP, modérateurs, ou toi seul.
- Longueur max. (un message trop long est coupé entre deux mots ; un texte sans espaces, comme le chinois ou le japonais, est coupé à la limite), délai entre deux messages d'un même viewer, taille max. de la file.
- Lire le pseudo avant le message, ignorer emotes et liens, utilisateurs ignorés (les bots sont ignorés par défaut), mots interdits.
- **Mots interdits** : ce sont des mots entiers, « con » ne bloque pas « content ». Les accents, la ponctuation, les pluriels et les lettres remplacées (« m3rde », « mer-de ») sont reconnus. Ajoute une étoile pour bloquer tous les mots qui commencent pareil : `idiot*`. Un pseudo qui contient un mot interdit n'est pas lu, mais son message l'est.
- **Sortie audio** : choisis un périphérique précis, par exemple un câble audio virtuel (VB-Cable) pour l'envoyer à OBS séparément. Sinon, capture simplement la sortie du bureau dans OBS. L'application retient l'appareil par son nom et le retrouve même si tu branches autre chose entre-temps. **Actualiser** relit la liste sans relancer. Si l'appareil choisi est débranché, la voix sort sur la sortie du système et un message te prévient.
- Volume, vitesse, expressivité (température, moteur classique seulement : plus bas = plus stable, plus haut = plus vivant).
- Mise à jour : version installée, recherche d'une nouvelle version, vérification au démarrage (voir *Mise à jour* plus haut).
- Calcul : automatique (le meilleur GPU disponible : NVIDIA, AMD, Intel ou Apple), un GPU précis, ou le processeur. La barre d'état indique l'accélérateur utilisé (ex. « Modèle : prêt sur GPU AMD (ROCm) : Radeon RX 7900 XTX »). Si la carte graphique tombe en panne ou manque de mémoire, la synthèse passe sur le processeur et la barre d'état le signale. L'application réessaie la carte au bout de 2 minutes, puis de moins en moins souvent (30 minutes au plus). Une autre erreur (fichier absent, internet coupé...) ne change pas de périphérique.

### Langues
- **Langue de l'interface** (Paramètres) : *Automatique* prend la langue de l'ordinateur si elle est disponible, sinon l'anglais. Le changement s'applique au redémarrage (l'application propose de redémarrer). L'arabe et l'ourdou s'affichent de droite à gauche.
- **Langue parlée par une voix** : elle se choisit à la création de la voix (« Langue parlée »). Le moteur léger parle 10 langues : français, anglais, espagnol, allemand, italien, portugais, russe, chinois, japonais et coréen ; il lit les autres en anglais. Le moteur expressif parle 23 langues : français, anglais, espagnol, allemand, italien, portugais, polonais, turc, russe, néerlandais, arabe, chinois, coréen, japonais, hindi, danois, grec, finnois, hébreu, malais, norvégien, suédois et swahili. Il **ne parle pas** le bengali, l'indonésien ni l'ourdou : l'interface existe dans ces langues, mais la voix ne peut pas les lire correctement (le malais est très proche de l'indonésien ; pour l'ourdou parlé, le hindi est le plus proche, mais il faut écrire en devanagari). Le moteur classique en parle 17 (pas le danois, le grec, le finnois, l'hébreu, le malais, le norvégien, le suédois ni le swahili, qu'il lit en anglais).
- Avec « Lire le pseudo avant le message », la phrase « pseudo dit : ... » est dite dans la langue de la voix.

## Antivirus

L'installateur est fabriqué publiquement par GitHub à partir du code de ce dépôt. Il contient du code Python lisible et le Python officiel de python.org. Les téléchargements se font uniquement depuis des sites officiels (python.org, pypi.org, pytorch.org, repo.radeon.com pour AMD, GitHub et Hugging Face pour les modèles). Le moteur léger télécharge aussi `llama-server`, un programme compilé publié par llama.cpp sur GitHub : son empreinte SHA-256 est vérifiée avant de l'utiliser.

Certains antivirus se méfient quand même des installateurs peu connus. Si le tien bloque un fichier :

1. **Vérifie que ton fichier est bien l'original** : chaque release publie `SHA256SUMS.txt`. Sous Windows, `certutil -hashfile Saumon-TTS-Setup.exe SHA256` doit donner la même empreinte. La mise à jour intégrée fait cette vérification toute seule.
2. **Signale le faux positif** à l'éditeur de l'antivirus, avec le lien de la release : [Microsoft Defender](https://www.microsoft.com/wdsi/filesubmission), [Bitdefender](https://www.bitdefender.com/submit), [Avast / AVG](https://www.avast.com/false-positive-file-form.php), [Kaspersky](https://opentip.kaspersky.com/). Une fois l'analyse faite, le fichier est débloqué pour tout le monde.
3. En attendant, ajoute le dossier Saumon-TTS aux exclusions de ton antivirus si tu fais confiance au fichier vérifié à l'étape 1.

## Dépannage
- **« Modèle : prêt sur Processeur » alors que j'ai une carte graphique** : mets à jour le pilote de ta carte (NVIDIA, AMD Adrenalin ou Intel), puis clique sur **Réparer l'installation** (onglet *Paramètres* ou menu *Fichier*) : PyTorch est remplacé si la carte détectée a changé. Vérifie aussi dans la table plus haut que ta carte est prise en charge.
- **Carte AMD sous Windows, erreur de DLL manquante** : installe le [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe). Désactive aussi Smart App Control s'il bloque ROCm.
- **Téléchargement d'un moteur coupé** : l'application reprend où elle en était, même après avoir été fermée. Le pourcentage s'affiche dans la barre d'état. S'il n'y a pas assez de place sur le disque, elle le dit avant de commencer.
- **« ton antivirus le bloque sans doute »** : l'antivirus a effacé un morceau du moteur léger. L'application le réinstalle une fois toute seule ; s'il disparaît de nouveau, ajoute le dossier indiqué aux exclusions de l'antivirus, puis attends 10 minutes ou relance l'application.
- **Fichier audio illisible** : vérifie qu'il se lit dans un lecteur multimédia ; sinon convertis-le en wav (Audacity, par exemple).
- **Message « réglages illisibles » ou « réglages invalides » au lancement** : le fichier `config/config.json` était abîmé. L'application repart avec des réglages sains et garde l'ancien fichier à côté, sous le nom `config.abime-<date>.json`.
- **Une voix apparaît avec ⚠ et « fiche illisible »** : ses extraits sont intacts dans `config/voices/`. Crée une nouvelle voix avec ces fichiers, puis supprime celle qui est abîmée.
- **Rien ne se passe dans le chat** : vérifie l'orthographe de la chaîne, le statut affiché à côté du champ (YouTube et TikTok ne se connectent que pendant un live), la case *TTS activé*, la permission choisie et l'onglet *Journal*.
- **« Saumon-TTS n'a pas pu démarrer »** : accepte la réparation proposée (sous macOS/Linux : relance `bash install.sh`). Si aucune fenêtre n'apparaît, ouvre le raccourci **Saumon-TTS (diagnostic)** du dossier de l'application : il montre l'erreur. En dernier recours, relance `Saumon-TTS-Setup.exe` dans le même dossier.
- **Dossier déplacé, les raccourcis ne marchent plus** : relance `Saumon-TTS-Setup.exe` en choisissant le nouvel emplacement. Tes réglages et tes voix sont conservés.
- **L'installation ou la réparation échoue** : le détail est dans `data/installation.log`.
- Les détails des erreurs sont dans `data/saumon-tts.log` (et `data/moteur-leger.log` pour le moteur léger).

## Licence

Saumon-TTS est un logiciel libre, sous licence [GNU GPL v3](LICENSE) (Copyright © 2026 creepysaumon). Tu peux l'utiliser, le modifier et le partager. Si tu distribues une version modifiée, elle doit rester sous GPL v3, avec son code source. Il est fourni sans aucune garantie.

Cette licence couvre le code de Saumon-TTS. Les modèles de voix, téléchargés à part, et les extraits audio fournis gardent leur propre licence (voir **Licences** en haut de page). En particulier, le moteur classique (XTTS-v2) reste réservé à un usage **non commercial**. La lecture du chat TikTok utilise [TikTokLive](https://github.com/isaackogan/TikTokLive), sous licence AGPL v3 modifiée, qui encadre son usage dans un service en ligne proposé à d'autres.

---

Tu veux modifier le code ou lancer les tests ? Voir le [guide de développement](https://github.com/creepysaumon/Saumon-TTS/blob/main/DEVELOPPEMENT.md).
