# Architecture de Saumon-TTS

Ce document explique où se trouve chaque responsabilité, comment les fils de l'application se partagent les ressources, et où intervenir pour ajouter un moteur de voix, une plateforme de streaming ou un bruitage. Pour installer un environnement de travail, lancer les tests et publier une version, voir [DEVELOPPEMENT.md](DEVELOPPEMENT.md).

## Principes

- **Simple et explicite.** Des modules Python ordinaires, des classes là où un état doit vivre, des fonctions ailleurs. Pas de framework d'injection de dépendances : les objets sont créés dans `MainWindow.__init__` et passés en paramètre.
- **Le métier ne dépend pas de Qt.** `gui.py` affiche, pose les questions et lance les fils de travail. Tout ce qui touche aux voix, aux moteurs, aux chats et à la file de lecture se teste sans fenêtre (`tests/test_voice_service.py` vérifie que ces modules se chargent sans PySide6).
- **Lecture seule, anonyme, locale.** Aucun compte, aucun jeton, aucune télémétrie. Les chats sont lus comme un visiteur anonyme. Les modèles tournent sur le PC.
- **Données séparées.** `config/` (réglages, voix, sons de l'utilisateur, jamais touché par une mise à jour), `data/` (modèles téléchargés, journaux), `saumon_tts/` (code). Les formats de `config.json`, `meta.json`, `voix.pt`, `latents.pt` et `leger.npz` restent lisibles d'une version à l'autre.
- **Une abstraction doit résoudre un problème réel.** Les moteurs ont une interface commune parce que leur choix était dispersé dans huit endroits ; les bruitages partagent `sounds.play()` parce que pets et rots ne diffèrent que par des paramètres. Ailleurs, le code reste direct.

## Vue d'ensemble

| Module | Rôle |
|---|---|
| `main.py`, `pending.py`, `startup.py` | Lancement. `pending.finish()` termine une mise à jour coupée **avant tout autre import** : il n'importe rien de l'application. |
| `gui.py` | Fenêtre Qt : onglets, dialogues, confirmations, affichage des événements. Lance les travaux longs dans des fils et reçoit leurs résultats par les signaux de `Bridge`. |
| `voice_service.py` | Cycle de vie des voix : création, suppression, moteur, extraits d'émotion, nettoyage, préparation. Garde d'accord fichiers, caches et moteurs. |
| `voices.py` | Fichiers des voix (`VoiceLibrary`, `Voice`) : dossiers, `meta.json`, extraits, originaux. Aucune connaissance des moteurs. |
| `engine.py` | `TTSEngine` coordonne les moteurs ; un `Backend` par moteur (`ExpressiveBackend`, `ClassicBackend`, `LightBackend`) ; `resolve_engine()` est la seule règle de choix ; `MemoryCache` garde les analyses de voix. |
| `expressive.py`, `classic.py`, `light.py` | Les modèles eux-mêmes : VoxCPM2, XTTS-v2, Qwen3-TTS dans `llama-server`. |
| `compact.py`, `accel.py` | Poids compressés (8 et 4 bits) ; choix de la carte graphique, mémoire libre, reconnaissance des pannes de carte (`card_problem`, `CardRetry`). |
| `styles.py`, `mix.py`, `sounds.py` | Balises du chat (`(angry)`, `(vox:bob)`, `(fart)`...), montage voix + bruitages, tirage des bruitages. |
| `chat_base.py` | Socle commun des chats : `ChatMessage` et ses rôles, états de connexion, `Backoff`, `ChatClientBase`, `stop_all`. Ne dépend d'aucune plateforme. |
| `twitch_chat.py`, `kick_chat.py`, `youtube_chat.py`, `tiktok_chat.py` | Une plateforme chacun : connexion et lecture des messages. |
| `commands.py`, `banned.py`, `manual.py` | Commande `!tts` : permissions, délai, filtres, mots interdits, texte final ; manuel des commandes. |
| `player.py` | `SpeechQueue` : un fil de synthèse, un fil de lecture ; lecture progressive des messages de plusieurs morceaux (`can_start`) ; `render()` fabrique un message sans le jouer (export MP3). |
| `cleanup.py`, `separator.py` | Nettoyage des extraits (Hybrid Demucs). |
| `config.py`, `paths.py`, `i18n.py`, `errors.py`, `download.py`, `audio_io.py` | Réglages, emplacements, traductions, messages d'erreur, téléchargements vérifiés, lecture des fichiers audio et écriture en MP3. |
| `updater.py`, `update_dialog.py`, `windows_install.py`, `windows_recipe.py` | Mise à jour intégrée (recherche dans un fil au lancement, fenêtre « Nouvelle version disponible » : mettre à jour, plus tard, ignorer cette version) et installation Windows. |

## Dépendances entre modules

Les flèches vont de l'utilisateur vers ce qu'il utilise. Aucun module du cœur n'importe `gui.py`, et `chat_base.py` n'importe aucune plateforme.

```mermaid
graph TD
    main[main.py] --> pending[pending.py]
    main --> gui[gui.py]
    gui --> service[voice_service.py]
    gui --> player[player.py]
    gui --> commands[commands.py]
    gui --> platforms["twitch / kick / youtube / tiktok"]
    gui --> updater[updater.py]
    service --> voices[voices.py]
    service --> engine[engine.py]
    service --> cleanup[cleanup.py]
    player --> engine
    player --> voices
    commands --> chatbase[chat_base.py]
    commands --> styles[styles.py]
    platforms --> chatbase
    engine --> backends["Backend : expressif / classique / léger"]
    backends --> models["expressive.py / classic.py / light.py"]
    models --> compact[compact.py]
    models --> accel[accel.py]
    engine --> mix[mix.py]
    mix --> sounds[sounds.py]
    engine --> styles
    cleanup --> separator[separator.py]
    updater --> pending
```

Avant la refonte (0.4.1), `chat_base.py` et `commands.py` dépendaient de `twitch_chat.py`, et `gui.py` manipulait directement le verrou du moteur, les caches de `TTSEngine` et le séparateur.

## Parcours d'un message, du chat au haut-parleur

```mermaid
sequenceDiagram
    participant C as Fil du chat
    participant P as CommandProcessor
    participant Q as SpeechQueue
    participant S as Fil de synthèse
    participant E as TTSEngine
    participant L as Fil de lecture
    C->>C: message de la plateforme -> ChatMessage (rôles normalisés)
    C->>P: MainWindow._handle_chat (toujours dans le fil du chat)
    P->>P: commande, permission, délai, filtres, mots interdits
    P->>Q: add(TTSRequest) : refusé si la file est pleine
    Q->>S: file des demandes
    S->>E: stream(texte, voix) : verrou du moteur jusqu'au dernier morceau
    E->>E: balises -> segments ; Backend de chaque voix ; repli sur le processeur si la carte échoue
    E-->>S: morceaux prêts à jouer (un seul si bruitage ou effet : mix.assemble)
    S->>L: file audio (3 messages fabriqués d'avance au plus), dès que la suite arrivera à temps
    L->>L: un seul morceau : sounddevice.play ; plusieurs : un flux rempli au fur et à mesure ; !ttsskip coupe dans les 50 ms
```

`!ttsskip` marque le plus ancien message pas fini : en synthèse, il s'arrête entre deux morceaux (`Cancelled`) ; en lecture, il est coupé.

### Lecture progressive

`TTSEngine.stream()` rend un message morceau par morceau (`Piece` : le son, sa longueur de texte et celle des morceaux restants). Mis bout à bout, les morceaux donnent exactement le son de `synthesize()` : le découpage du texte (`split_text`, 220 à 250 caractères), les pauses et la vitesse ne changent pas. Un message avec un bruitage ou un effet sonore sort en un seul morceau : le volume d'un bruitage dépend de la phrase d'après, un effet porte sur tout son groupe.

`SpeechQueue._prepare` garde les morceaux tant que `can_start()` n'est pas sûr que la suite arrivera avant d'être entendue (durée et temps de calcul estimés d'après les morceaux déjà faits, 30 % de marge). Ensuite le message passe dans la file de lecture et ses morceaux suivent dans `job.parts`. Un message d'un seul morceau (le cas courant : la limite par défaut est de 200 caractères) ou trop lent à fabriquer est joué d'un seul tenant, comme avant. Le message n'est jamais gardé deux fois : soit `job.audio`, soit les morceaux. Il est rendu dès la fin de sa lecture.

Une panne de la carte au milieu d'un message fait passer sur le processeur sans refaire les morceaux déjà rendus.

## Cycle de vie d'une voix

1. **Création** (`VoiceService.create`) : les fichiers sont convertis en `sample_NN.wav` dans `config/voices/<dossier>/`, puis nettoyés si demandé (un nettoyage à la fois). La mémoire du séparateur est rendue, puis le moteur de la voix est chargé et l'analyse. Si la voix ne peut pas être enregistrée, rien ne reste sur le disque. Si seul son moteur échoue, elle reste disponible (`Outcome.not_ready`) et sera analysée à sa première phrase.
2. **Analyse** : chaque Backend garde son analyse sur disque (`voix.pt` pour l'expressif, `latents.pt` pour le classique, `leger.npz` pour l'extrait imité par le léger, dans le dossier de la voix ou de l'émotion) et en mémoire (`MemoryCache`). Une analyse en mémoire est liée à la signature des extraits (`files_signature` : date de création de la voix, date et taille de chaque fichier) : un extrait remplacé, ou une voix supprimée puis recréée sous le même nom, ne peuvent jamais réutiliser une ancienne analyse.
3. **Nettoyage / retour aux originaux** (`VoiceService.clean`, `restore`) : le séparateur travaille dans `<dossier>.tmp` sans verrou ; le verrou du moteur n'est pris que pour remplacer les fichiers. Un extrait modifié pendant le nettoyage est gardé tel quel ; une voix supprimée pendant le nettoyage n'est pas recréée.
4. **Changement de moteur** (`VoiceService.set_engine`) : seul `meta.json` change ; la voix est préparée pour son nouveau moteur. Une voix réglée sur le classique sans licence acceptée est lue par l'expressif (`resolve_engine`).
5. **Suppression** (`VoiceService.delete`) : le dossier, ses dossiers temporaires, un doublon de même nom et une ancienne copie dans `data/voices/` sont effacés, les analyses oubliées. La suppression n'attend pas la fin d'une phrase en cours.

## Cycle de vie d'un moteur

```mermaid
stateDiagram-v2
    [*] --> Absent
    Absent --> Chargé : load() (téléchargé la première fois)
    Chargé --> Chargé : prepare() / speak()
    Chargé --> Absent : unload() (place sur la carte, plus aucune voix, retour sur la carte)
    Chargé --> SurProcesseur : panne de la carte (moteurs PyTorch : tous ensemble)
    SurProcesseur --> Absent : CardRetry prêt et place libre -> déchargé, rechargé sur la carte
    Absent --> [*] : close() à la fermeture
```

- **Chargement** à la demande : au lancement, les moteurs des voix existantes (`engines_for`) ; ensuite, celui de la voix qui parle.
- **Déchargement** : `_make_room` libère la carte avant d'y charger un moteur, dans l'ordre de `BACKENDS` (les gros d'abord, le léger en dernier). Le léger est « patient » : il ne retire qu'un moteur inutilisé depuis 5 minutes, sinon il démarre sur le processeur. `release_unused` décharge un moteur qui ne sert plus à aucune voix.
- **Pannes de carte** : pour les moteurs PyTorch (`follows_card`), une vraie erreur de carte (`accel.card_problem`) les fait passer tous sur le processeur ; `CardRetry` décide quand réessayer la carte. Le léger gère seul ses pannes dans `llama-server` (`own_errors`) : il redémarre sur le processeur sans entraîner les autres.

## Concurrence

### Fils

| Fil | Rôle |
|---|---|
| Interface (Qt) | Affichage et décisions de l'utilisateur. Ne fait aucun travail long, ne prend aucun verrou du moteur. |
| `tts-synth` | Synthèse des messages, un à la fois. Prend une place parmi `AHEAD` (3) avant chaque message : il n'attend jamais la lecture en tenant le verrou du moteur. |
| `tts-play` | Lecture audio. Rend une place à chaque message dont la lecture commence. |
| `<plateforme>-chat` | Un par chat connecté : connexion, reconnexion, messages. |
| `voice-clean`, `voice-restore`, fils sans nom de `gui.py` | Création, préparation, changement de moteur, nettoyage, chargement des moteurs, mise à jour. |
| `llama-server` | Programme à part (moteur léger), arrêté avec l'appli. |

### Verrous et ordre d'acquisition

Toujours dans cet ordre, jamais l'inverse :

1. `VoiceService._clean_lock` : un nettoyage (ou retour aux originaux) à la fois.
2. `TTSEngine.lock` (réentrant) : tenu pendant le chargement d'un moteur, l'analyse d'une voix et la synthèse brute d'un message ; pendant `stream()`, jusqu'au dernier morceau (le générateur est lu ou fermé dans le fil qui l'a commencé, et ce fil ne fait que ranger les morceaux, sans jamais attendre). Pris par `VoiceLibrary.clean/restore` le temps de remplacer des fichiers. Jamais tenu pendant la séparation ni pendant `mix.assemble`.
3. `voices._CARD_LOCK` : lecture et écriture des `meta.json` (Windows refuse de remplacer un fichier ouvert).

Verrous indépendants, jamais tenus en même temps qu'un autre : `MemoryCache._lock` (instants), `SpeechQueue._lock` (liste des messages), `SpeechQueue._sound_lock` (lecture en cours), `_Feed._lock` (son à jouer, lu par la fonction de rappel de la sortie audio), `CommandProcessor._lock` (délais par viewer), `VoiceService._loading_lock`, `sounds._cache_lock`, `Cleaner._lock`.

### Règles

- Un travail qui peut durer plus de quelques millisecondes ne tourne jamais dans le fil de l'interface. Son résultat revient par un signal de `Bridge`.
- `forget_voice()` ne prend pas le verrou du moteur : il est appelé par l'interface pendant qu'une phrase peut être en cours. Les caches ont leur propre verrou court, et leurs entrées sont de toute façon liées aux fichiers.
- Les tests de concurrence provoquent les croisements avec des événements, des barrières ou des verrous tenus exprès ; quand un croisement dépend de l'ordonnanceur de Python, ils le rendent très probable (`sys.setswitchinterval`). Ils n'attendent jamais « un peu » pour voir.
- **Fermeture** : les chats sont arrêtés ensemble (`stop_all`, 3 s au plus en tout), la file est abandonnée (`SpeechQueue.shutdown`), puis `llama-server` est arrêté.

## Mémoire

- **Carte graphique** : chaque moteur déclare `vram_needed`. Avant un chargement, `_make_room` mesure la mémoire libre, jeux compris (`accel.free_memory`), et décharge ce qu'il faut. Sans mesure possible (Apple, processeur), rien n'est déchargé d'office. Les réglages qui tiennent chaque moteur autour d'1 Go (poids compressés, codec sur le processeur, mémoire de travail qui suit la phrase...) sont décrits dans DEVELOPPEMENT.md : ne les change pas sans mesure ni écoute.
- **Mémoire du PC** : les analyses de voix restent en mémoire tant que le moteur est chargé ; elles sont oubliées avec la voix, ou quand le moteur est déchargé (classique). Le séparateur est rendu après chaque série de nettoyages, avant les préparations.

## Ajouter un moteur de voix

1. Écris le modèle dans son module (comme `expressive.py`) : téléchargement figé (révision et SHA-256, voir `download.py`), chargement, synthèse d'une phrase.
2. Écris son `Backend` (voir le Protocol dans `engine.py` et `EchoBackend` dans `tests/test_backends.py`) : `load`, `unload`, `on_card`, `to_cpu`, `prepare`, `speak` (qui rend du son à 48 kHz, morceau par morceau), `forget`, `close`, et ses attributs (`vram_needed`, `needs_license`, `follows_card`, `patient`, `max_chars`, `own_errors`). Garde ses analyses dans des `MemoryCache` avec `files_signature`.
3. Ajoute-le à `BACKENDS` (sa place fixe l'ordre de déchargement) et, s'il doit se charger au lancement dans un ordre précis, à `LOAD_ORDER`.
4. Ajoute son code à `voices.ENGINES` pour qu'il soit proposé, et ses libellés dans `gui.py` (`ENGINE_LABELS`, `ENGINE_SHORT`, `ENGINE_HELP`), traduits dans les 9 catalogues (`python scripts/i18n_strings.py`).
5. Si sa licence doit être acceptée, `needs_license = True` : `resolve_engine` fera lire ses voix par l'expressif tant qu'elle ne l'est pas. Le dialogue d'acceptation (`MainWindow.ensure_license`) est aujourd'hui propre à XTTS : ajoute le sien.
6. Ses émotions : `styles.instruction()` (consigne écrite), extraits d'émotion de la voix (`Voice.style_samples`), ou rien. Ses langues : une fonction comme `light_language` qui replie les langues inconnues sur l'anglais.
7. Tests : un faux modèle dans `conftest.py`, ses cas propres, et un passage dans `test_backends.py`. Puis mesure la mémoire graphique et écoute avant de le proposer.

`TTSEngine`, `VoiceService`, `SpeechQueue` et l'interface n'ont pas à changer.

## Ajouter une plateforme de streaming

1. Crée `<plateforme>_chat.py` avec une classe qui hérite de `ChatClientBase` : `platform`, `label`, `normalize()` si le nom de chaîne a une forme particulière, `_connect_and_listen()` (se connecte, appelle `self._status(..., CONNECTED)`, puis `self.emit(message)` pour chaque message ; lève `OfflineError` si la chaîne n'est pas en live) et `_interrupt()` (débloque une attente réseau pour `stop()`).
2. Construis les messages avec `make_message(platform, user, nom affiché, texte, chaîne, rôles)`. Les rôles ne viennent que de ce que la plateforme montre publiquement, traduits dans `ROLES` (`broadcaster`, `moderator`, `vip`, `subscriber`) ; un rôle inconnu est ignoré. Ne donne jamais un rôle d'après le seul pseudo, sauf si la plateforme garantit qu'il est celui du propriétaire (sur Twitch, l'identifiant est unique et la chaîne porte son nom).
3. **Lecture seule et anonyme** : aucun jeton, aucun compte, aucun mot de passe, rien n'est écrit dans le chat. Si la plateforme l'exige, elle n'est pas intégrable.
4. Ajoute-la à `PLATFORMS` dans `gui.py`, à `DEFAULT_CONFIG` dans `config.py` (`<plateforme>.channel`), et les textes à traduire.
5. Tests : un faux serveur (voir `tests/fake_servers.py`), connexion, reconnexion, rôles, live terminé.

## Ajouter un bruitage

`sounds.play()` sert à tous les bruitages ; ce qui les distingue tient dans un `Kind` de la table `KINDS` de `sounds.py`.

1. Ajoute une entrée à `KINDS` : balises reconnues dans le chat, son de secours (ou aucun), fréquence des doubles et triples, rythme des séries, variation de hauteur, `same_person`.
2. Mets les enregistrements dans `saumon_tts/assets/sounds/<nom>/` (ogg), avec leur licence CC0 vérifiée et une ligne dans `CREDITS.md` (un test le contrôle). Le dossier de l'utilisateur `config/sounds/<nom>/` est créé tout seul.
3. Ajoute la ligne du manuel (`manual.py`) et ses traductions.
4. Améliore `play()` plutôt que d'écrire un cas particulier. Les tests de `test_sounds.py` sont paramétrés par bruitage : ajoute-le à leurs paramètres.

## Choix et raisons

| Choix | Raison | Écarté |
|---|---|---|
| Un `Backend` par moteur, un registre `BACKENDS`, un `typing.Protocol` | Le choix et le traitement des moteurs étaient répartis dans huit méthodes et dans l'interface. Les moteurs gardent chacun leur code : rien n'est mis en commun de force (le léger est un programme à part). | Classe de base abstraite commune à tous (le léger n'a rien de PyTorch) ; plug-ins chargés dynamiquement (aucun besoin). |
| Analyses en mémoire liées aux fichiers (`files_signature`) | La cohérence ne dépendait que d'appels à `forget_voice()` au bon moment, sans verrou. | Prendre le verrou du moteur dans l'interface (elle se figerait pendant une phrase). |
| `VoiceService` sans Qt | Testable sans fenêtre ; l'interface ne connaît ni verrous ni caches. | Un service par opération (trop de petites classes pour un seul cycle de vie). |
| Rôles normalisés dans `ChatMessage`, déduits des tags sinon | Les permissions ne dépendent plus de badges Twitch ; une extension qui construit un message à l'ancienne garde exactement les mêmes droits. | Supprimer les badges (casserait les extensions et des tests existants). |
| Pas de framework (injection de dépendances, bus d'événements, asyncio partout) | Des objets passés en paramètre suffisent ; les fils sont peu nombreux et leurs rôles stables. | — |
| Lecture progressive seulement entre morceaux déjà existants, avec `can_start` | Gagne sur les messages longs ou à plusieurs voix sans toucher au son : découpage, pauses et prosodie identiques. Ne joue que si la suite arrivera à temps : jamais de blanc au milieu d'un message. | Découper la première phrase à part (change la prosodie) ; lecture dans la phrase (le léger rend son son par fenêtres de 5,8 s, l'expressif et le classique perdraient leurs protections : nouvelle prise d'une phrase muette ou sans fin, fin de syllabe) ; échauffer les modèles au chargement (calcul spéculatif sur la carte pendant le jeu). |
