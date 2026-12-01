import time

import pandas as pd
import src.utils.constant as constant
from pathlib import Path


# methode to get all rome macros
def get_rome_macros():
    referentiel = pd.read_excel(constant.REFERENTIEL_ROME).drop_duplicates(subset=constant.COLONNES[0], keep="first")
    referentiel = referentiel[constant.COLONNES].reset_index(drop=True)
    return referentiel

def tasks_to_extract():
    return _get_task(constant.FILE_EXTRACT, column_name="extractions")

def save_extracted_task(df):
    _save_excel(df, constant.OUTPUT_DIR_EXTRACTED)

# method to get the extracted tasks for format task step
def tasks_to_format():
    """Les fichiers du dernier lancement de l'étape extract (même date, part1, part2...)."""
    files = sorted(Path(constant.OUTPUT_DIR_EXTRACTED).glob("*_part*.xlsx"))
    if not files:
        raise FileNotFoundError(f"aucun fichier dans {constant.OUTPUT_DIR_EXTRACTED} : lancer d'abord l'étape extract (-ex)")
    last_run = files[-1].name.rsplit("_part", 1)[0]
    files = [f for f in files if f.name.startswith(last_run)]
    print(f"Fichiers lus : {[f.name for f in files]}")
    return _get_task([dict(path=f, column="task", sheet=0) for f in files])

def save_formatted_tasks(df):
    _save_excel(df, constant.OUTPUT_DIR_FORMATTED)

def task_to_embed():
    return _get_task(constant.FILE_EMBEDDING)
    
# method to save ranking for embedding step
def save_embedding_results(df, top_k=constant.TOP_K):
    macros = get_rome_macros().set_index(constant.COLONNES[0])

    new_cols = {}
    for k in range(1, top_k + 1):
        col = f"macro_{k}"
        if col not in df.columns:
            break
        new_cols[f"macro_{k}_en"] = df[col].map(macros["libelle_macro_competence_en"])
        new_cols[f"domaine_macro_{k}"] = df[col].map(macros["domaine_competence"])
        new_cols[f"enjeu_macro_{k}"] = df[col].map(macros["enjeu_competence"])
        new_cols[f"objectif_macro_{k}"] = df[col].map(macros["objectif"])


    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    _save_excel(df, constant.OUTPUT_DIR_EMBEDDING)


# method to get all tasks for qwen step
def task_for_qwen():
    return _get_task(constant.FILES_QWEN)

# method to save results for qwen step
def save_qwen_results(df):
    _save_excel(df, constant.OUTPUT_DIR_QWEN)

def save_qwen_checkpoint(df):
    path = constant.CHECKPOINT_DIR / "qwen.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.reindex(columns=constant.QWEN_COLUMNS).to_csv(path, mode="a", header=not path.exists(),
                                            index=False, encoding="utf-8")


# method to get Nemotron ratings for triplets step
def task_for_triplets():
    return _get_task(constant.FILES_TRIPLETS)


# method to save triplets (anchor, positive, negative) for embedding training
def save_triplets(df):
    _save_excel(df, constant.OUTPUT_DIR_TRIPLETS)


def _save_excel(df, column):
    time_save = time.strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(column)
    output_dir.mkdir(exist_ok=True)
    for part, start in enumerate(range(0, len(df), constant.EXCEL_MAX_ROWS), 1):
        path = output_dir / f"{time_save}_part{part}.xlsx"
        df.iloc[start:start + constant.EXCEL_MAX_ROWS].to_excel(path, index=False, engine="xlsxwriter")

def _get_task(files, column_name = "task"):
    dfs = []
    for file in files:
        df = pd.read_excel(file["path"], sheet_name=file["sheet"], engine="calamine")
        df = df.rename(columns={file["column"]: column_name})
        df[column_name] = df[column_name].fillna("").astype(str).str.strip()
        df["source_file"] = Path(file["path"]).name   
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)