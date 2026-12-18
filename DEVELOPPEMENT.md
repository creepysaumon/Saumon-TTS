# Développement de Saumon-TTS

Ce guide s'adresse à ceux qui modifient le code. Pour installer et utiliser l'application, voir le [README](README.md). Pour savoir où se trouve chaque responsabilité, comment les fils se partagent les ressources et comment ajouter un moteur, une plateforme ou un bruitage, voir [ARCHITECTURE.md](ARCHITECTURE.md).

## Travailler depuis git

```
git clone https://github.com/creepysaumon/Saumon-TTS.git
```

- **macOS / Linux** : `bash install.sh`.
- **Windows** : avec n'importe quel Python 3.11, `python -m saumon_tts.windows_install` crée `python/` et installe tout. Ensuite, `python\python.exe main.py` lance l'application.

Un dossier cloné se met à jour avec `git pull` : la mise à jour intégrée le refuse, pour ne pas écraser ton travail.

## Structure du projet

```
main.py              point d'entrée
ARCHITECTURE.md      composants, fils, verrous, ajout d'un moteur, d'une plateforme, d'un bruitage
installateur/        Saumon-TTS-Setup.exe (Inno Setup), contenu des paquets, essai complet
scripts/             textes à traduire ; banc de mesure de la latence (mesure_latence.py) ;
                     detect-gpu.ps1 ne sert qu'aux mises à jour depuis la 0.4.0
install.sh           installation macOS / Linux
lancer.sh            lancement macOS / Linux
upgrade.sh           mise à jour (macOS / Linux) vers la dernière version (garde réglages, voix et modèle)
tests.sh             tests automatiques (macOS / Linux)
tests/               code des tests
python/              Python portable embarqué (créé par l'installation)
config/              personnalisation de l'utilisateur (jamais dans git) :
  config.json        réglages (créé au premier lancement, modifiable à la main)
  voices/            voix (un dossier par voix : extraits wav, analyses voix.pt, latents.pt et
                     leger.npz, styles/ = extraits d'émotion,
                     originaux/ = extraits d'avant nettoyage)
  sounds/fart/       bruits de pet ajoutés (mp3, wav...), en plus de ceux fournis
  sounds/burp/       rots ajoutés, de la même façon
data/models/         modèles de voix téléchargés (se retéléchargent tout seuls)
data/saumon-tts.log  journal
saumon_tts/          code source
```

## Moteurs de voix

- **Classique** (`saumon_tts/classic.py`) : XTTS-v2. Le timbre et le ton sont calculés sur 60 s d'extraits au plus, puis gardés dans `latents.pt`, dans le dossier de la voix. Pour une émotion, il prend le ton de l'extrait d'émotion de la voix. S'il n'y en a pas, il ajoute l'écart entre un acteur ému et le même acteur neutre (`saumon_tts/assets/emotions/`). Une phrase est limitée à 5 s + 4 fois le débit normal, comme pour le moteur léger, et redemandée une fois si elle atteint cette limite ou si elle est muette. Sur 50 phrases enregistrées le 12/12/2026, la plus lente qui soit normale faisait 5,6 caractères par seconde ; la limite coupe sous 3,75 environ. Pour un texte de plus de 70 caractères, c'est la limite du modèle (25 s) qui joue.
- **Expressif** (`saumon_tts/expressive.py`) : VoxCPM2. La référence est le passage de 60 s le plus parlé et le plus vivant des extraits, gardée dans `voix.pt`. L'émotion est une courte consigne écrite entre parenthèses devant le texte (« en colère, crie »). Les parenthèses tapées dans le chat sont donc retirées avant la synthèse.
- **Léger** (`saumon_tts/light.py`) : Qwen3-TTS 0.6B Base, fichiers GGUF publiés par mradermacher (Q8_0). Il tourne dans `llama-server`, le programme officiel de llama.cpp (version figée, variante Vulkan ou Metal), téléchargé avec le modèle dans `data/models/qwen3tts/` ; toutes les empreintes SHA-256 sont vérifiées. Le serveur écoute sur 127.0.0.1 avec une clé tirée au hasard et s'arrête avec l'appli ; son journal est `data/moteur-leger.log`. La référence est le passage de 15 s le plus posé des extraits (gardé dans `leger.npz`, dans le dossier de la voix, avec la signature des extraits : le choisir prend plusieurs secondes) (et le tirage est plus sage que celui du serveur, voir `SAMPLING`, pour éviter les envolées dans les aigus), ou l'extrait de l'émotion demandée s'il existe. Le modèle rate parfois une phrase (muette, ou sans fin jusqu'au garde-fou de durée) : elle est redemandée une seule fois, et les silences autour de la voix sont retirés (`trim_silence`). En cas de panne sur la carte, il redémarre sur le processeur sans toucher aux autres moteurs.
- `saumon_tts/engine.py` : `resolve_engine()` choisit le moteur de chaque voix (licence du classique refusée ou moteur inconnu : expressif). `TTSEngine` coordonne : verrou, place sur la carte, repli sur le processeur si le GPU échoue, retour sur la carte. Chaque moteur a son `Backend` (chargement, analyse des voix, synthèse, caches en mémoire) déclaré dans `BACKENDS`. Toute l'application sort du son à 48 kHz.
- `saumon_tts/sounds.py` tire les bruitages au sort : les 60 % joués le plus récemment sont exclus, la hauteur et la vitesse varient ensemble de ±6 % (comme une bande, sans étirement numérique), le volume est réglé en LUFS sans écrêter. `play()` sert pour tous les bruitages ; ce qui distingue les pets des rots (balises, fréquence, rythme et longueur des séries, son de secours) tient dans la table `KINDS`. Améliore `play()` plutôt qu'un bruitage en particulier. Deux fichiers `freesound_<n°>_1` et `freesound_<n°>_2` viennent de la même prise : ils peuvent s'enchaîner dans une rafale.
- `saumon_tts/mix.py` assemble la voix et les bruitages : silences autour, volume du bruitage calé sur la phrase voisine. La vitesse réglée et les émotions ne touchent que la voix ; les effets demandés ((echo), (demon)...) touchent aussi le bruitage.
- **Mémoire graphique du moteur léger** : mesurée avec le compteur Windows « GPU Process Memory » sur RTX 5080, i9-13900KF, llama.cpp b13171. Avant : 2,9 Go au départ, puis 5 Go après quelques phrases. Maintenant : 0,79 Go, stable sur 200 phrases (10 extraits imités, 8 phrases). Ce qui compte, dans `light.py` :
  - `--no-mmproj-offload` : le codec (poids 0,38 Go, calcul 0,88 Go) tourne sur le processeur. Une phrase prend 2,4 s en médiane au lieu de 1,3 s. Pas sur Mac, où la mémoire est partagée.
  - `-ub 64` (tampon de calcul de 77 Mo au lieu de 617) et `-c 2048` (224 Mo au lieu de 448). `-b` ne change rien.
  - `GGML_VK_DISABLE_COOPMAT2=1` : sans ce réglage, le pilote NVIDIA réserve 2 Go de plus, que llama.cpp ne demande pas. Avec lui, le codec ne doit pas tourner sur la carte : son cassé, sans message d'erreur.
  - Testés et écartés : cache KV en q8_0 (0,1 Go de moins, un peu plus lent), moitié des couches sur le processeur (0,43 Go, un quart plus lent sur les phrases longues). Flash Attention est déjà active par défaut.
  - Avant de changer un de ces réglages, écoute ou retranscris le son : plusieurs combinaisons sont rapides, sobres et inaudibles.
- **Mémoire graphique du classique et de l'expressif** : même compteur, même PC (6 voix, phrases de 1 à 13 s). Classique : 2,6 Go au pic avant, 0,92 Go maintenant. Expressif : 6,0 Go avant, 1,0 Go maintenant. Les deux chargés ensemble : 1,5 Go. Environ 0,3 Go de chaque total sont pris par CUDA lui-même, quoi qu'on charge.
  - `compact.py` : les poids restent en 8 ou 4 bits et chaque couche décompresse les siens au moment du calcul. C'est du PyTorch simple, sans dépendance de plus.
  - Classique : poids en 8 bits, analyse des voix sur le processeur, mémoire de travail en demi-précision (`_short_memory`), son fabriqué par morceaux (`_in_pieces`). Une phrase prend environ un quart de temps en plus, et reste trois fois plus rapide que sa lecture.
  - Expressif : modèle de langage en 4 bits, gardé dans la mémoire du PC et envoyé couche par couche (`keep_in_ram`), reste du modèle en 8 bits, encodeur et décodeur de son sur le processeur. La mémoire de travail suit la longueur de la phrase au lieu de prévoir 20 minutes de son.
  - L'envoi des poids demande une liaison PCIe correcte. Sous 8 Go/s (`SLOW_LINK`), le modèle de langage va sur la carte si elle a la place : 2 Go au lieu de 1. Une carte au repos ralentit sa liaison, d'où l'insistance de `link_speed`.
  - La diffusion est enregistrée au premier pas, puis rejouée par la carte (CUDA Graph) : 30 ms par pas au lieu de 112. C'est ce qui compense le temps perdu ailleurs. NVIDIA seulement.
  - Sur Mac et sur processeur, les modèles sont chargés comme avant. Cartes AMD et Intel : pas essayé.
- **Partage de la carte** (`TTSEngine._make_room`) : avant de charger un moteur, l'appli regarde la mémoire libre, jeux compris (`accel.free_memory` : sous Windows, PyTorch ne compte pas les autres programmes). Elle décharge les moteurs dans l'ordre de `BACKENDS` : d'abord l'autre gros moteur, puis le léger si ça ne suffit pas. Le léger (`patient`) ne retire qu'un moteur inutilisé depuis 5 minutes ; sinon il démarre sur le processeur. Un moteur qui ne sert plus à aucune voix est déchargé. Sans mesure possible (Apple, processeur), rien n'est déchargé d'office.
- **Panne de la carte** : `accel.card_problem` distingue une vraie erreur de la carte (mémoire pleine, pilote, calcul absent) du reste, d'après le type et le texte de l'erreur. Seule la première fait passer les moteurs sur le processeur (`TTSEngine._fall_back_to_cpu`). Une `RuntimeError` au texte inconnu ne compte qu'à la deuxième d'affilée. `CardRetry` décide quand réessayer ; jamais si un calcul manque. Les mots reconnus pour AMD, Intel et Apple n'ont pas été vérifiés sur de vraies cartes.
- **Sortie audio** : enregistrée sous la forme « nom (système audio) », car les numéros de PortAudio changent à chaque branchement. Un ancien réglage par numéro est converti au lancement. PortAudio ne lit la liste qu'à son démarrage : `SpeechQueue._restart_sound` le redémarre (0,05 s), jamais pendant une lecture.
- **Messages d'erreur** (`saumon_tts/errors.py`) : l'interface affiche `explain(exc)`, une phrase simple et traduite ; le détail technique va dans le journal avec `log.exception`.
- **Téléchargements** (`saumon_tts/download.py`) : un seul mécanisme pour les quatre modèles et `llama-server`. Version figée (numéro de révision et empreinte SHA-256 dans le code), reprise avec l'en-tête `Range`, place vérifiée avant de commencer. Pour changer de version d'un modèle, change la révision, les tailles et les empreintes ensemble. Les modèles déjà installés ne sont pas retéléchargés. `llama-server` est réinstallé s'il manque un de ses fichiers utiles (liste dans `fichiers.json`, écrite à l'installation).
- `voxcpm` est installé avec `--no-deps` (`requirements-modele.txt`) : ses dépendances utiles sont dans `requirements.txt`.

- **Fin des phrases** : VoxCPM2 s'arrête souvent au milieu de la dernière syllabe. `LateStop` retarde son signal de fin de 3 pas (0,48 s), puis `trim_tail` coupe au premier vrai silence. L'appli ajoute 0,25 s de silence après chaque message (`END_SECONDS`).

## Rots

- Les rots passent par `play()`, comme les pets, avec leurs réglages dans `KINDS["burp"]`. Un rot double ou triple réunit des enregistrements de la même personne, reconnue au début du nom de fichier (`voix12-3_...`), de préférence sans rejouer un rot récent. Sans enregistrement utilisable, la phrase est lue sans bruitage : il n'y a pas de rot de synthèse.
- **Ajouter un rot** : licence CC0 vérifiée et ligne dans `CREDITS.md` (un test le contrôle). Le bruit de fond doit être au moins 50 dB sous le rot (pondération A). On coupe, on filtre sous 60 Hz et on met des fondus courts, mais on ne débruite pas : si ça ne suffit pas, on écarte l'enregistrement.

## Nettoyage des extraits

- `saumon_tts/cleanup.py` décide quoi garder : la voix seule, ou l'extrait tel quel s'il est déjà propre (reste sous -25 dB) ou si la séparation a raté. `saumon_tts/separator.py` contient le séparateur : Hybrid Demucs, fourni avec torchaudio (~320 Mo, téléchargé au premier nettoyage dans `data/models/hdemucs/`, empreinte vérifiée). Le code de Demucs est sous licence MIT.
- `VoiceLibrary.clean()` repart toujours des originaux, travaille dans `config/voices/<voix>.tmp`, puis remplace les fichiers et efface les caches des deux moteurs sous le verrou du moteur. En cas d'erreur, rien ne change. `VoiceService.clean()` enchaîne les voix (une seule à la fois), rend la mémoire du séparateur, puis l'interface fait préparer les voix nettoyées.

## Voix

`saumon_tts/voice_service.py` (sans Qt) est le seul point d'entrée pour créer, supprimer, nettoyer, changer de moteur ou d'extraits d'émotion : il garde d'accord fichiers, analyses en mémoire et moteurs. L'interface n'appelle que lui, depuis ses fils de travail, et se charge des questions et des messages. Les analyses en mémoire sont liées aux fichiers (`engine.files_signature`) : n'ajoute pas d'appel à `forget_voice()` pour la cohérence, il ne sert qu'à rendre la mémoire plus tôt.
- Dans `meta.json`, `cleaned` vaut `true` (fait), `false` (refusé ou annulé par l'utilisateur) ou est absent (voix d'avant la 0.3.2 ou échec : l'appli essaie au lancement).

## Mise à jour

`updater.py` télécharge et vérifie l'archive (une version sans empreinte SHA-256 est refusée), puis `pending.py` l'installe en deux temps : tout est copié dans `.maj-en-cours/`, puis chaque fichier est déplacé à sa place, `saumon_tts/__init__.py` (la version) en dernier. `main.py` appelle `pending.finish()` avant tout autre import, pour terminer une mise à jour coupée. `pending.py` n'importe donc rien de l'application : garde-le ainsi. Si les dépendances ont changé, `data/installation-a-finir` fait reproposer l'installation à chaque lancement, jusqu'à ce que l'installation aille au bout.

Une erreur au lancement passe par `startup.py` : une fenêtre (celle de Windows, sans Qt) et le détail dans `data/saumon-tts.log`.

## Installation Windows

- `installateur/Saumon-TTS.iss` copie l'application et un Python officiel dans `.installation/`, puis lance `saumon_tts/windows_install.py --fenetre`, qui crée `python/` et installe les dépendances. L'avancement passe par des lignes `@etape`, `@avance`, `@detail` et `@erreur`.
- **Réparer l'installation** lance le même module, depuis une copie du Python de l'application dans `.installation/` : on ne peut pas remplacer un programme ouvert. Les paquets auxquels il manque des fichiers sont réinstallés, les autres ne sont pas retéléchargés. Journal : `data/installation.log`.
- L'installateur n'est pas signé, par choix.
- `.github/workflows/installateur.yml` le fabrique à chaque pull request et lance `installateur/essai.py` : installation neuve, réparation, mise à jour d'une vraie 0.4.0, désinstallation. Le fichier est à télécharger dans l'onglet *Actions*.
- **Mise à jour depuis la 0.4.0** : elle cherche `-windows.zip` dans la release et peut lancer son ancien `install.bat`, qui appelle `scripts/detect-gpu.ps1`. Garde les deux. Les `.bat` sont retirés au premier lancement (`remove_old_scripts`), une fois les raccourcis créés.

## Réglages et fiches des voix

- `config.json` et les `meta.json` s'écrivent avec `paths.write_text_atomic` : une coupure laisse l'ancien fichier intact.
- `load_config()` vérifie chaque réglage d'après son type dans `DEFAULT_CONFIG` (et `_LIMITS`, `_CHOICES`). Un réglage invalide revient à sa valeur par défaut, un fichier illisible est remplacé. Dans les deux cas, l'ancien fichier est d'abord copié (`config.abime-<date>.json`), et `config.NOTICES` dit à l'interface quoi annoncer. Un nouveau réglage numérique doit avoir ses bornes dans `_LIMITS`.
- `voices.voice_key()` dit si deux noms désignent la même voix, dans tous les alphabets. `slugify()` ne sert plus qu'à nommer les dossiers : sans lettre latine, il donnait « voix » pour tous les noms. `folder_name()` y ajoute une empreinte dans ce cas. Un dossier existant n'est jamais renommé.
- `VoiceLibrary.unreadable()` donne les voix dont la fiche est abîmée. Elles restent visibles dans la liste et ne sont jamais effacées sans confirmation.

## Chats

`saumon_tts/chat_base.py` contient tout ce qui est commun aux plateformes (`ChatMessage`, états, `Backoff`, `ChatClientBase`, `stop_all`) et n'importe aucune plateforme. Les permissions lisent `ChatMessage.roles` (`broadcaster`, `moderator`, `vip`, `subscriber`) : chaque client les remplit d'après ce que sa plateforme affiche publiquement ; un message construit sans rôles les déduit de ses tags avec les règles de Twitch. Chaque chat a son fil, qui se reconnecte tout seul. `Backoff` double l'attente à chaque échec (60 s au plus) et repart de 1 s après une connexion qui a tenu une minute. Une connexion morte sans prévenir est repérée en 75 s sur Twitch (rien reçu pendant 60 s, puis un `PING` resté 15 s sans réponse) et en 90 s sur Kick.

## File de lecture

`player.py` a deux fils, synthèse et lecture, qui doivent vivre autant que l'appli : tout ce qui peut échouer pour un message reste dans `_prepare` et `_play`, dont les erreurs sont annoncées sans arrêter la boucle. `!ttsskip` marque le plus ancien message pas encore fini. S'il est en synthèse, le moteur l'abandonne entre deux phrases (`Cancelled`) : une phrase commencée va jusqu'au bout. À la fermeture, `shutdown()` abandonne tout sans annonce.

Un message de plusieurs morceaux (plus de 220 à 250 caractères, ou plusieurs voix ou émotions) peut commencer à jouer avant la fin de sa synthèse : voir « Lecture progressive » dans ARCHITECTURE.md. Il passe alors par un flux audio à fonction de rappel (`_Feed`) au lieu de `sounddevice.play`. Le faux `sounddevice` des tests (`tests/conftest.py`) imite les deux ; sa « carte » va `speed` fois plus vite que le temps réel.

À la lecture seulement (pas à l'export), chaque message reçoit `LEAD_SECONDS` de silence avant la voix et `TAIL_SECONDS` après : une carte son USB avale souvent le début d'un flux qui vient de s'ouvrir. Avec le réglage `audio.keep_open` (« Garder la sortie audio ouverte »), un seul flux à fonction de rappel reste ouvert entre les messages et joue du silence quand il n'y a rien à dire (`_play_kept`) ; il est fermé à l'actualisation de la liste des sorties et à la fermeture de l'appli. Après chaque enregistrement des Paramètres, l'interface appelle `SpeechQueue.apply_output_settings()` : si le réglage est décoché ou la sortie changée, le flux est rendu tout de suite au repos, ou par le fil de lecture à la fin du message en cours (avec la marge `TAIL_SECONDS`). Cet appel n'attend jamais `_sound_lock` : un drapeau est levé, et celui qui tient le verrou refait la vérification en le lâchant (`_settle_output`). La nouvelle sortie n'est ouverte qu'au message suivant.

## Mesurer la latence

`scripts/mesure_latence.py` mesure le délai entre une commande `!tts` et le premier son. Rien ne tourne dans l'application : il se lance à la main. Il passe par le même chemin que le chat (`CommandProcessor.process`, puis `SpeechQueue.add`), avec une copie d'une voix dans un dossier temporaire (`SAUMON_TTS_HOME`, réglages par défaut, modèles pris par un lien). `--code` choisit le code mesuré : la même commande compare deux versions.

```
python\python.exe scripts\mesure_latence.py --sortie
git archive 40a0cb0 | tar -x -C data\latence\orig
python\python.exe scripts\mesure_latence.py --code data\latence\orig --appli . --moteur leger --voix macron --courts 50 --json data\latence\leger-orig.json
python\python.exe scripts\mesure_latence.py --code . --appli . --moteur leger --voix macron --courts 50 --json data\latence\leger-branche.json
```

- Le son n'est pas joué : une sortie muette note l'instant où le premier échantillon non silencieux lui est remis. La latence de la vraie sortie s'y ajoute (`--sortie`, mesurée avec du silence : 182 ms sous MME sur le PC de test). Pas d'enregistrement en boucle de la vraie sortie.
- Scénarios : premier message après le chargement, messages variés (moyen, deux phrases, long de 381 caractères avec la limite de Twitch, émotion, effet, bruitage, anglais), messages après une « relance » (analyses oubliées en mémoire, gardées sur disque), messages courts à chaud, rafales de trois messages.
- Pour chaque message : premier son, fin, filtrage, attente en file et du verrou, référence, chaque inférence, nouvelles prises (léger et classique), conversion, vitesse, montage, blanc après le message précédent. Mémoire : RAM de Python et de `llama-server` (0,1 s), carte entière (`nvidia-smi`, 0,25 s) et, sous Windows, mémoire dédiée de chaque processus (compteur « GPU Process Memory », 1 s).
- Les résultats ne contiennent ni texte de chat ni son. `--simule RTF` remplace le modèle par un faux, pour vérifier le banc : jamais une mesure du matériel.
- Alterne les versions (ABBA) et garde les mêmes réglages, la même voix et les mêmes conditions (appli fermée, priorité normale).

## Traductions

Les traductions sont dans `saumon_tts/locales/<langue>.json` (texte français → traduction). `python scripts/i18n_strings.py` liste les textes manquants.

## Tests automatiques

Les tests vérifient l'appli sans jouer de son ni télécharger le modèle : la carte son et le modèle de voix sont simulés, et de faux serveurs remplacent Twitch, Kick, YouTube et TikTok.

- **Windows** : `python\python.exe -m pip install -r requirements-dev.txt` (une fois), puis `python\python.exe -m pytest`.
- **macOS / Linux** : `./tests.sh`.

`tests.sh` installe `pytest` au premier lancement. Tu peux passer des options à pytest, par exemple `-k twitch` pour ne lancer que les tests du chat.

Ce qui est couvert :
- **Commandes du chat** : syntaxe, choix de la voix, permissions par rôle, délai par viewer, emotes, liens, mots interdits (contournements, faux positifs, pseudos), utilisateurs ignorés, commande pour passer.
- **Chat Twitch** : lecture des messages IRC, connexion anonyme, PING/PONG, reconnexion, connexion morte, contre un faux serveur.
- **Chats Kick, YouTube, TikTok** : rôles, emotes, connexion, reconnexion, live terminé, contre de faux serveurs (websocket Kick, pages et API YouTube, bibliothèque TikTokLive simulée).
- **Multi-live** : Twitch + Kick en même temps vers la même file, sans superposition, et plusieurs chats qui ajoutent des messages au même instant.
- **Voix** : lecture de nombreux formats audio et vidéo (m4a, opus, wma, mp4, mkv, webm...), nettoyage des silences, refus sans consentement, audio trop court, suppression.
- **Nettoyage** (séparateur simulé) : décision, originaux, retour en arrière, voix existantes nettoyées une seule fois, échec sans conséquence, voix supprimée pendant le nettoyage.
- **Moteur léger** (faux serveur) : repli sur le processeur, redémarrage, extrait imité, silences retirés sans couper les consonnes faibles, phrase ratée redemandée une fois.
- **Téléchargements** (site local) : reprise après une coupure ou une fermeture, empreintes, disque plein, avancement, moteur léger abîmé par un antivirus.
- **Panne de la carte graphique** : erreurs reconnues, retour sur la carte après un délai, carte occupée par un jeu, modèle perdu avec le pilote.
- **Moteur** : fin des phrases jouée en entier, découpage du texte, cache des voix.
- **Registre des moteurs** (`test_backends.py`) : règle de choix, quatrième moteur fictif branché sans toucher à `TTSEngine`, analyses jamais réutilisées par une voix recréée ou un extrait remplacé.
- **Cycle de vie des voix sans fenêtre** (`test_voice_service.py`) : création, préparation ratée, suppression pendant une phrase, nettoyage sans le verrou du moteur, voix supprimée ou extrait remplacé pendant le nettoyage, un seul nettoyage à la fois, séparateur rendu avant la préparation, cœur chargé sans PySide6.
- **Socle des chats** (`test_chat_base.py`) : aucune dépendance à une plateforme, rôles identiques aux règles de la 0.4.1 sur plus de 1 000 combinaisons de tags, rôles impossibles à élargir, chats arrêtés ensemble.
- **Concurrence** (`test_concurrency.py`) : oubli d'une voix pendant qu'une synthèse range ses analyses.
- **Bruitages** : pas de répétition rapprochée, timbre qui change d'un pet à l'autre, doubles et triples, volume, absence de clic, silences autour de la voix. Graines fixes : le résultat est toujours le même.
- **File de lecture** : ordre, volume, sortie audio, passer (pendant la lecture, la synthèse ou la pause), vider, pause, erreurs qui n'arrêtent pas la file.
- **Mise à jour** : choix de la bonne archive, vérification SHA-256, remplacement du code sans toucher à config/, data/ ni python/, détection des dépendances modifiées, coupure à chaque étape puis reprise, disque plein.
- **Installation Windows** (pip simulé) : étapes, réparation, changement de carte, annulation, place sur le disque, retrait des anciens `.bat`.
- **Lancement** : message et journal quand un composant manque.
- **Fichiers abîmés** : `config.json` et fiches de voix coupés, vides, mal encodés ou aux valeurs invalides ; coupure pendant l'enregistrement.
- **Dossier config** : déplacement automatique des anciens réglages, voix et sons, sans rien écraser.
- **Interface** : réglages enregistrés, création de voix, onglet Tester et export MP3, et un scénario complet du chat Twitch jusqu'au son.

Sur GitHub, les tests tournent aussi automatiquement sur Windows et Linux à chaque push sur `main` et à chaque pull request (onglet *Actions*). Ceux de macOS se lancent à la main depuis cet onglet.

## Versions des dépendances

Toutes les versions sont figées dans `requirements*.txt`, y compris celles des dépendances indirectes, et les modèles le sont dans le code (`expressive.py`, `classic.py`, `light.py`, `separator.py`). Pour les mettre à jour, installe les nouvelles versions dans un dossier à part, lance les tests, écoute chaque moteur, puis recopie les numéros. Vérifie que chaque paquet existe pour Python 3.11 et 3.12 (cartes AMD sous Windows), Windows, Linux et macOS. Un changement de `requirements.txt` relance l'installation chez les utilisateurs à la mise à jour suivante (un commentaire modifié suffit). Sous Windows, les versions de Python et de PyTorch sont dans `saumon_tts/windows_recipe.py` : si tu les changes, augmente `RECIPE`.

## Publier une version

1. Mets à jour `__version__` dans `saumon_tts/__init__.py` (par exemple `0.2.0`) et pousse ce changement.
2. Crée et pousse le tag correspondant :
   ```
   git tag v0.2.0
   git push origin v0.2.0
   ```
3. GitHub relance les tests, fabrique et essaie l'installateur Windows, construit les paquets, puis crée la Release avec les fichiers à télécharger. Si le tag ne correspond pas à `__version__`, rien n'est publié.
4. GitHub met une liste de changements automatique. Pour de vraies notes : `gh release edit v0.2.0 --notes-file notes.md`.
