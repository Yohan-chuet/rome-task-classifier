"""
Prépare le dataset au format attendu par Training / Model.classify_texts.

Format attendu par le code :
    dict_train = {macro: [competence, ...]}
    dict_eval  = {macro: [competence, ...]}
    chunks_eval = liste alignée avec eval_comp (même ordre que l'aplatissement de dict_eval)

Règles appliquées :
    - 1 seule extraction (chunk) par tâche : on garde la première occurrence.
    - Split train/eval fait PAR TÂCHE (aucune tâche dans les deux), stratifié par label.
    - Tout label qui est dans dict_eval est aussi dans dict_train (sinon le "gold" n'existerait
      pas dans le référentiel). Un label avec 1 seule tâche va uniquement dans train.

Usage :
    python prepare_data.py                      # génère dataset_clean.xlsx
    from prepare_data import load_dicts         # puis dans ton code :
    dict_train, dict_eval, chunks_train, chunks_eval = load_dicts("dataset_clean.xlsx")
"""
import sys

import numpy as np
import pandas as pd

import src.utils.constant as constant




def dedupe_one_extraction(df: pd.DataFrame) -> pd.DataFrame:
    """Garde une seule ligne (donc un seul chunk) par tâche, ordre d'origine conservé."""
    return df.drop_duplicates(subset=["label", "task"], keep="first").reset_index(drop=True)


def split_by_label(df: pd.DataFrame, test_size: float = constant.TEST_SIZE, seed: int = constant.SEED) -> pd.DataFrame:
    """Ajoute une colonne 'split' (train/eval), stratifiée par label."""
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index)
    for _, idx in df.groupby("label").groups.items():
        idx = np.array(idx)
        n = len(idx)
        if n < 2:
            continue  # 1 seule tâche : reste dans train
        n_eval = max(1, int(round(n * test_size)))
        n_eval = min(n_eval, n - 1)  # toujours >= 1 tâche en train
        split.loc[rng.choice(idx, size=n_eval, replace=False)] = "eval"
    out = df.copy()
    out["split"] = split
    return out


def to_dicts(df: pd.DataFrame):
    """DataFrame -> ({label: [tasks]}, {label: [chunks]}), alignés position par position."""
    tasks, chunks = {}, {}
    for label, task, chunk in zip(df["label"], df["task"], df["chunk"]):
        tasks.setdefault(label, []).append(task)
        chunks.setdefault(label, []).append(chunk)
    return tasks, chunks


def load_dicts(path: str = "dataset_clean.xlsx"):
    """Charge dataset_clean.xlsx et renvoie dict_train, dict_eval, chunks_train, chunks_eval.

    chunks_* ont la même structure que dict_* : en aplatissant chunks_eval comme classify_texts
    aplatit dict_eval, on obtient une liste de chunks alignée avec eval_comp.
    """
    df = pd.read_excel(path, sheet_name="complet")
    dict_train, chunks_train = to_dicts(df[df["split"] == "train"])
    dict_eval, chunks_eval = to_dicts(df[df["split"] == "eval"])
    return dict_train, dict_eval, chunks_train, chunks_eval


def flatten(d: dict) -> list:
    """Même aplatissement que dans classify_texts."""
    return [v for values in d.values() for v in values]


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "dataset.xlsx"
    dst = sys.argv[2] if len(sys.argv) > 2 else "dataset_clean.xlsx"

    raw = pd.read_excel(src)
    df = raw.drop(columns=["macro"])  # booléen constant à False
    df = dedupe_one_extraction(df)
    df = split_by_label(df)
    df["description"] = "Tâche: " + df["task"] + " ; Description: " + df["chunk"]  # même format que la source

    cols = ["label", "task", "chunk", "description", "split"]
    df = df[cols]
    train, ev = df[df.split == "train"], df[df.split == "eval"]

    stats = (
        df.pivot_table(index="label", columns="split", values="task", aggfunc="count", fill_value=0)
        .reindex(columns=["train", "eval"], fill_value=0)
        .assign(total=lambda x: x["train"] + x["eval"])
        .reset_index()
    )

    notes = pd.DataFrame({"Notes": [
        f"Source : {src} ({len(raw)} lignes, {raw['task'].nunique()} tâches, {raw['label'].nunique()} labels).",
        "Colonne 'macro' supprimée (False sur toutes les lignes).",
        "1 seule extraction (chunk) par tâche : première occurrence conservée.",
        f"Split par tâche, stratifié par label, {int(constant.TEST_SIZE*100)}% eval (min 1 en train), seed={constant.SEED}.",
        "Les labels à 1 seule tâche sont uniquement dans train.",
        "Les chunks sont tronqués à 512 caractères dans la source (certains finissent en milieu de mot).",
        "Feuilles : complet (tout + colonne split), train, eval, stats_labels.",
    ]})

    with pd.ExcelWriter(dst, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="complet", index=False)
        train.to_excel(w, sheet_name="train", index=False)
        ev.to_excel(w, sheet_name="eval", index=False)
        stats.to_excel(w, sheet_name="stats_labels", index=False)
        notes.to_excel(w, sheet_name="notes", index=False)

        from openpyxl.styles import Alignment, Font, PatternFill
        widths = {"label": 45, "task": 60, "chunk": 80, "description": 80, "split": 8,
                  "train": 10, "eval": 10, "total": 10, "Notes": 110}
        for ws in w.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(name="Arial", bold=True, color="FFFFFF", size=10)
                cell.fill = PatternFill("solid", fgColor="305496")
                ws.column_dimensions[cell.column_letter].width = widths.get(cell.value, 15)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.font = Font(name="Arial", size=10)
                    cell.alignment = Alignment(vertical="top")

    # Contrôles
    assert not df.duplicated(["label", "task"]).any(), "tâche dupliquée"
    assert set(ev.label) <= set(train.label), "label d'eval absent du train"
    assert not (set(train.task) & set(ev.task)), "fuite de tâches train/eval"
    d_tr, d_ev, c_tr, c_ev = load_dicts(dst)
    assert len(flatten(d_ev)) == len(flatten(c_ev))
    print(f"OK -> {dst}")
    print(f"  tâches : {len(df)} | train : {len(train)} | eval : {len(ev)}")
    print(f"  labels : {df.label.nunique()} (train) {train.label.nunique()} / (eval) {ev.label.nunique()}")