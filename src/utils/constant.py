# method to get data from a source
import os
from pathlib import Path


TEST = False
EXCEL_MAX_ROWS = 1_048_575
ROOT = Path(__file__).resolve().parents[2]   # src/utils/constant.py -> racine du dépôt
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"

REFERENTIEL_ROME = DATA_DIR / "reference" / "rome_competence_v2.xlsx"

#//============Data for extract step============//
OUTPUT_DIR_EXTRACTED = DATA_DIR / "02_extracted"
EXTRACTION_KEY = ["word", "label", "char_start", "char_end"]
FILE_EXTRACT = [
    dict(path=DATA_DIR / "01_raw" / "extractions.xlsx", column="extractions", description="description", sheet=0),
]

#//============Data for format step============//
# entrée : le dernier lancement de l'étape extract trouvé dans OUTPUT_DIR_EXTRACTED (voir sources.tasks_to_format)
OUTPUT_DIR_FORMATTED = DATA_DIR / "03_tasks"
MIN_TASK_LENGTH = 5   # caractères
MIN_NBR_WORDS = 2     # donc pas un mot seul

#//============Data for embedding step============//

MODEL = dict(
    model_name=str(MODEL_DIR / "nvidia_top_score" / "Nemotron-3-Embed-8B-BF16_bs64" / "checkpoint-84"),
    prefix_document="passage: ",
    prefix_query="query: ",
)
FILE_EMBEDDING = [
    dict(path=DATA_DIR / "03_tasks" / "lx_task_70k_pinq_exploded.xlsx", column="extraction", sheet=0),
]
OUTPUT_DIR_EMBEDDING = DATA_DIR / "04_embedding"
TOP_K = 10           # nombre de macros gardées par tâche
BLOC = 5000          # tâches encodées entre deux sauvegardes
BATCH_ENCODE = 32    # taille des lots sur la carte (32 laisse de la marge avec un modèle 8B)

COLONNES = ["libelle_macro_competence", "libelle_macro_competence_en", "objectif", "domaine_competence"]

#//============Data for qwen step============//
FILES_QWEN = [
    # output of classer_embedding.py, task column, context column shown to Qwen (None = no context)
    dict(path="echantillon_100_par_macro.xlsx", column="word", description="description"),
    # dict(path="./classes_embedding/large_data_2026-11-09-10-03-23_part1_classe.xlsx", column="word", description="description"),
    # dict(path="./classes_embedding/large_data_2026-11-09-10-03-23_part2_classe.xlsx", column="word", description="description"),
]
OUTPUT_DIR_QWEN = "classes_qwen"
CHECKPOINT_DIR = Path(OUTPUT_DIR_QWEN) / "checkpoints"

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = "qwen3.8:latest"
NUM_CTX = 8192 
THINKING = False      # True = Qwen thinks before answering (better but much slower)
MIN_GPU_SHARE = 0.95  # below this share of Qwen on the GPU, Ollama runs it partly on the CPU (far too slow)
CHECK_GPU_EVERY = 100 # tasks between two GPU checks / progress messages
QWEN_COLUMNS = ["task", "description", "qwen_1", "qwen_2", "qwen_3", "qwen_4", "qwen_5", "not_a_task", "alert"]

# Question asked to Qwen (same as classer_macro/qwen.py, evaluated in Claude_AZ)
SYSTEM_PROMPT = """You classify a work TASK, extracted from a job posting, into the French ROME skills framework.
You are given a numbered list of candidate macro-competences (skill groups). Each line is `number. macro-competence  [objective it belongs to]`.

RULES
1. Classify the TASK itself. CONTEXT is an excerpt of the job posting the task comes from; use it only to disambiguate a vague task. Never classify the CONTEXT.
2. Choose only among the numbered candidates. Prefer the candidate whose scope matches the main action of the task; personal qualities and soft skills are valid macro-competences.
3. Give your 5 best candidates, most likely first.
4. Set "not_a_task" to true only if the TASK is not a work activity or skill at all (e.g. a working condition, a benefit, a company slogan, a meaningless fragment). Still give your 5 candidates.
5. Reply with JSON only:
{"choices": [7, 2, 11, 4, 1], "not_a_task": false}"""

USER_PROMPT = """CANDIDATES
{candidates}

TASK: {task}
CONTEXT: {context}"""

#//============Data for triplets step============//
FILES_TRIPLETS = [
    # sortie de Nemotron (__pink/ask_agent_macro.py) : notes 1 / 0.5 / 0 sur le top 3 de l'embedding
    dict(path=DATA_DIR / "05_qwen" / "70k_offres_llm_NO_exemple.xlsx", sheet="data", column="task"),
]
OUTPUT_DIR_TRIPLETS = DATA_DIR / "06_triplets"
CONTEXT_CHARS = 3000   # taille de la fenêtre de description dans l'ancre (= ce que Nemotron a vu)

#//============Data for benchmark step============//
NO_TRAINING = 0
LORA = 1
FINE_TUNING = 2

SEED = 42
TEST_SIZE = 0.2

