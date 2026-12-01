# CLAUDE.md

Guide pour travailler dans ce dépôt sans tout relire. Le README explique l'installation et le lancement pour les humains ; ce fichier dit comment le code est construit et quelles règles suivre.

**Garder ce fichier à jour : après chaque changement du code, mettre à jour CLAUDE.md dans la même foulée** si le changement touche ce qui est décrit ici (structure, étapes, flux des données, conventions, commandes, scores de référence, pièges connus). Retirer un point de « Inachevé et pièges connus » dès qu'il est corrigé, et en ajouter un dès qu'un nouveau problème est trouvé. Mettre aussi à jour le README si l'installation ou le lancement changent.

## Le projet

On classe des **tâches** extraites d'offres d'emploi (français et anglais) dans les **464 macro-compétences** du référentiel ROME (`data/reference/rome_competence_v2.xlsx`, sans les savoir-être). On classe la tâche, parfois avec le passage de l'offre autour d'elle ; on ne classe jamais l'offre entière.

Méthode : un modèle d'embedding Nemotron-3-Embed-8B entraîné en LoRA (`model/nvidia_top_score/…/checkpoint-84`) propose les 10 macros les plus proches. Qwen (via Ollama) peut ensuite choisir parmi ces 10. Il n'y a **pas de reranker** : il a été testé et jugé inutile.

Score de référence sur le benchmark (1 829 tâches) : @1 = 0,533, @3 = 0,816, @10 = 0,951. Le @1 plafonne vers 0,55 pour tous les modèles testés, Qwen compris : la cause principale est que beaucoup de macros se recouvrent et que la vérité terrain n'en garde qu'une par tâche.

## Lancer

Toujours depuis la racine du dépôt, avec `-m` :

```powershell
python -m src.main -ex -ft          # étapes au choix : -ex -ft -em -qw -tr
python -m src.evaluation.benchmark
```

Tous les imports commencent par `src.` (`import src.utils.constant as constant`). `python src/main.py` ne marche pas. Garder ce style pour tout nouveau fichier.

## Structure

```
src/main.py              lit les options et lance les étapes dans l'ordre fixe : extract → format → embedding → qwen → triplets
src/step/step.py         classe de base Step : run() affiche le nom et la durée, et appelle process()
src/step/*.py            une étape = une classe Step avec name et process()
src/utils/constant.py    TOUS les chemins, fichiers d'entrée et réglages
src/utils/sources.py     TOUTE la lecture et l'écriture de fichiers
src/utils/task_repair.py réparation des tâches coupées (étape format)
src/utils/verbs.py       détection du verbe d'action en 1er mot, FR + EN (étape format)
src/models/embedding_model.py   chargement et encodage pour l'étape embedding (préfixes pris dans constant.MODEL)
src/training/embeddings.py      entraînement LoRA et classify_texts (utilisé par le benchmark)
src/evaluation/benchmark.py     benchmark : pseudo-vecteur True/False × alpha 1,0 → 0,1
src/evaluation/chunks.py        chargement du jeu annoté (train / eval)
data/  model/            non versionnés (.gitignore)
```

### Flux des données

| Étape | Classe | Entrée | Sortie | Colonne de la tâche |
|---|---|---|---|---|
| extract | `Extract` | `data/01_raw/extractions.xlsx` (colonne `extractions` = liste de dicts) | `data/02_extracted/` | `word` renommée `task` |
| format | `FormatTask` | le dernier lancement dans `02_extracted` (trouvé par `sources.tasks_to_format`) | `data/03_tasks/` | `task` (réparée), `task_raw` (d'origine) |
| embedding | `Embedding` | `FILE_EMBEDDING` | `data/04_embedding/` | `task` + `macro_1..10`, `score_1..10` |
| qwen | `AgentLLM` | `FILES_QWEN` | `classes_qwen/` | |
| triplets | `Triplets` | `FILES_TRIPLETS` (notes de Nemotron) | `data/06_triplets/` | |

## Conventions

- **Ajouter une étape** : une classe `Step` dans `src/step/`, ses fichiers et réglages dans `constant.py`, ses fonctions de lecture/écriture dans `sources.py`, une option dans `main.py`.
- **Fichiers d'entrée** : listes de dicts `dict(path=..., column=..., sheet=...)` dans `constant.py`. `sources._get_task` renomme `column` en `task` et ajoute `source_file`. La clé `sheet` est obligatoire.
- **Écriture** : `sources._save_excel` écrit `<date>_part<n>.xlsx`, découpé à 1 048 575 lignes (limite Excel). Ne jamais écraser un fichier existant.
- **Excel** : lecture avec `engine="calamine"`, écriture avec `engine="xlsxwriter"` (les deux sont bien plus rapides que openpyxl sur des centaines de milliers de lignes).
- **Langue** : noms de variables, fonctions et fichiers en anglais ; commentaires, docstrings et messages affichés en français.
- **Les étapes ne suppriment pas de lignes sans le dire** : chaque filtre affiche combien de lignes il retire et pourquoi.

## Règles de l'utilisateur

- **Code le plus simple et le plus court possible.** Pas de couches d'abstraction, de classes ou d'options qui ne servent pas tout de suite. L'utilisateur doit pouvoir relire et comprendre le code.
- **Ne pas modifier le référentiel ROME sans validation** (fusion ou ajout de macros). Ne jamais ajouter de macros ni de tâches dans les savoir-être professionnels.
- **Ne pas déduire le fonctionnement des noms de dossiers ou de commits** : lire le code, ou demander.
- Il y a aussi un ancien dossier de recherche hors du dépôt (`Documents/Clustering/TestBM25/`, dont `__reranker_model/` et `reformatage_tache/`). Ce dépôt en est la version propre ; ne pas y recopier du code sans le simplifier.

## Environnement

- Windows, PowerShell. Python 3.11 dans `.venv`.
- GPU : RTX 3090, 24 Go. Le 8B prend ~17 Go : ne pas charger deux modèles 8B en même temps, et pas d'embedding pendant que Qwen occupe la carte.
- Ollama sur `http://localhost:11434`, modèle `qwen3.8:latest`. Il faut ≥ 95 % du modèle sur la carte, sinon c'est beaucoup trop lent.
- La console Windows est en cp1252 : lancer avec `PYTHONIOENCODING=utf-8` si les accents posent problème dans les sorties.

## Inachevé et pièges connus

- **Étape qwen pas lançable** : `AgentLLM` appelle `sources.load_checkpoint()`, qui n'existe pas. Les entrées de `FILES_QWEN` n'ont pas de clé `sheet`, et `OUTPUT_DIR_QWEN` est un chemin relatif, pas sous `DATA_DIR`.
- **Préfixes en dur** : `"query: "` / `"passage: "` sont écrits en dur dans `training/embeddings.py` et dans la signature de `classify_texts`, au lieu de venir de `constant.MODEL`.
- **Seuils du filtre de l'étape format** : `MIN_TASK_LENGTH = 5` caractères et `MIN_NBR_WORDS = 2` mots. L'étape a été vérifiée identique à l'ancien `reformatage_tache/main.py` sur 30 000 lignes.
- Les valeurs de la colonne `status` de l'étape format restent en français (`ok`, `repare`, `repare_mot_seul`, `fusionne`, `a_verifier`, `irrecuperable`).
