# rome-task-classifier

Classe les tâches extraites des offres d'emploi dans les macro-compétences du référentiel ROME (France Travail).

Le code est une suite d'étapes. Chaque étape lit le résultat de la précédente dans `data/` et écrit le sien dans le dossier suivant.

## Installation

Il faut Python 3.11 et une carte NVIDIA pour les étapes embedding et benchmark (le modèle 8B prend environ 17 Go).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements_classer_embedding.txt
```

Le fichier installe PyTorch en version CUDA 12.6. Sans carte NVIDIA, les étapes extract et format marchent, mais pas l'embedding.

Pour l'étape Qwen, il faut aussi [Ollama](https://ollama.com) avec le modèle `qwen3.8:latest`, lancé sur `http://localhost:11434`.

## Les étapes

| Option | Étape | Lit | Écrit |
|---|---|---|---|
| `-ex` | **extract** | `data/01_raw/extractions.xlsx` | `data/02_extracted/` |
| `-ft` | **format** | le dernier lancement de extract dans `data/02_extracted/` | `data/03_tasks/` |
| `-em` | **embedding** | le fichier listé dans `FILE_EMBEDDING` | `data/04_embedding/` |
| `-qw` | **qwen** | les fichiers listés dans `FILES_QWEN` | `classes_qwen/` |
| `-tr` | **triplets** | les notes de Nemotron listées dans `FILES_TRIPLETS` | `data/06_triplets/` |

- **extract** : chaque offre contient une liste de tâches extraites. L'étape fait une ligne par tâche, avec sa position dans la description et l'identifiant de l'offre (`sha512_part`).
- **format** : nettoie les tâches sans en perdre.
  1. Répare les mots coupés par l'extraction (« sti » devient « gestion ») et remet les fragments dans leur phrase ([src/utils/task_repair.py](src/utils/task_repair.py)).
  2. Garde les vraies tâches : au moins 5 caractères, au moins 2 mots, et un verbe d'action en premier mot, en français ou en anglais ([src/utils/verbs.py](src/utils/verbs.py)).
  3. Retire les doublons : la même tâche dans la même offre.

  La colonne `task` contient la tâche réparée, `task_raw` la tâche d'origine, et `status` ce qui lui est arrivé.
- **embedding** : compare chaque tâche aux 464 macros avec le modèle entraîné et garde les 10 plus proches (`macro_1` à `macro_10`, avec leur score).
- **qwen** : Qwen choisit la bonne macro parmi les 10 candidates de l'embedding. *Étape pas encore terminée* : `sources.load_checkpoint()` manque.
- **triplets** : fabrique les exemples (tâche, bonne macro, mauvaise macro) pour réentraîner l'embedding, à partir des notes de Nemotron.

Les fichiers à lire, les dossiers de sortie et les réglages (seuils du filtre, modèle, nombre de candidats…) sont tous dans [src/utils/constant.py](src/utils/constant.py).

Les sorties sont découpées en fichiers de 1 048 575 lignes au plus (la limite d'Excel), nommés par date : `2026-12-01_10-31-00_part1.xlsx`, `…_part2.xlsx`…

## Lancer le main

Depuis la racine du dépôt, en mettant une ou plusieurs options :

```powershell
python -m src.main -ex -ft
```

Les étapes s'exécutent toujours dans l'ordre extract → format → embedding → qwen → triplets, peu importe l'ordre des options.

Il faut lancer avec `python -m src.main` depuis la racine, et non `python src/main.py`, sinon les imports `src.…` ne marchent pas.

## Lancer le benchmark

Le benchmark mesure si la bonne macro est en 1re, 3e, 5e ou 10e position sur 1 829 tâches annotées à la main.

```powershell
python -m src.evaluation.benchmark
```

- **Données** : `data/reference/dataset_clean_mod.xlsx` (feuille `complet`, colonne `split` = train / eval).
- **Modèle testé** : celui de `constant.MODEL`. Pour en tester un autre, modifier `list_models` dans [src/evaluation/benchmark.py](src/evaluation/benchmark.py).
- **Réglages testés** : chaque combinaison de :
  - **pseudo-vecteur** : `False` = on compare la tâche au nom de la macro ; `True` = à la moyenne de ses 40 premières tâches d'entraînement ;
  - **alpha** : de 1,0 à 0,1. 1,0 = la tâche seule ; plus alpha baisse, plus le passage de l'offre autour de la tâche compte.
- **Résultats** dans `resultats/` :
  - `scores.xlsx` : une ligne par réglage ; les nouveaux résultats sont ajoutés à la suite, l'historique est gardé ;
  - `<modèle>_top10.xlsx` : les 10 macros proposées pour chaque tâche, un onglet par réglage.

Meilleur résultat actuel (checkpoint-84, sans pseudo-vecteur, alpha 1,0) : @1 = 0,533, @3 = 0,816, @5 = 0,884, @10 = 0,951.

## Organisation du code

```
src/
  main.py               choix des étapes et lancement
  step/                 une classe par étape (extract_task, format_task, embedding, agent_llm, triplets)
  utils/constant.py     tous les chemins et réglages
  utils/sources.py      lecture et écriture des fichiers de chaque étape
  utils/task_repair.py  réparation des tâches (étape format)
  utils/verbs.py        détection du verbe d'action (étape format)
  models/               chargement du modèle d'embedding
  evaluation/           benchmark
  training/             entraînement de l'embedding
data/                   données (non versionnées)
model/                  modèles entraînés (non versionnés)
```
