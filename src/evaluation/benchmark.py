import gc
import os
import re

import pandas as pd
import torch

# Imports de fichiers locaux
from src.training.embeddings import Model as EmbeddingModel
import src.constant as constant
from chunks import load_dicts, flatten
from tabulate import tabulate



class Benchmark:
    def __init__(self, model_name, model_type, batchsize=64, trust_remote_code=False, training=constant.NO_TRAINING, dict_train=None, rows=None,
                 batch_encode=32):
        """Loader le modèle qu'on souhaite benchmark (batch_encode = taille des lots à l'encodage)"""
        self.batchsize = batchsize
        self.model_type = model_type
        if model_type == "embedding":
            self.model_class = EmbeddingModel(model_name=model_name, batchsize=batchsize, training=training, dict_train=dict_train,
                                              batch_encode=batch_encode)


    def classify(self, dict_train=None, dict_eval=None, pseudo_embeddings=None,
             prefix_document="passage: ", prefix_query="query: ", topk=50,
             embedding_output=None, chunks_eval=None, alpha=1.0):
        if self.model_type == "embedding":
            return self.model_class.classify_texts(
                dict_train=dict_train,
                dict_eval=dict_eval,
                chunks_eval=chunks_eval,      # liste alignée avec eval_comp (ou None)
                alpha=alpha,                  # 1.0 = extraction seule
                pseudo_embeddings=pseudo_embeddings,
                prefix_document=prefix_document,
                prefix_query=prefix_query,
                topk=topk,
            )
        elif self.model_type == "multi-vector-embedding":
            return self.model_class.classify_texts(
                                                        dict_train              = dict_train,
                                                        dict_eval               = dict_eval,
                                                        pseudo_embeddings       = pseudo_embeddings,
                                                        topk                    = topk
                                                    )
        elif self.model_type == "cross-encoder":
            return self.model_class.classify_texts(
                                                        retrieval_output        = embedding_output, 
                                                        top_k                   = topk
            )
        else:
            print("WARNING: Method - " + str(self.model_type) + " - not implemented")

    def hits_at_k(self, results, ks=[1, 5, 10]):
        n = len(results)
        counts = {k: 0 for k in ks}
        for row in results:
            texts = [r["text"] for r in row["ranked"]]
            for k in ks:
                if row["gold"] in texts[:k]:
                    counts[k] += 1
        return [counts[k] / n for k in ks]


RESULTS_DIR = "resultats"


def topk_to_df(results, k=10):
    """Une ligne par tâche : tâche, bonne macro, son rang dans le top k (vide si absente), puis macro/score 1..k."""
    rows = []
    for r in results:
        ranked = r["ranked"][:k]
        texts = [x["text"] for x in ranked]
        row = {
            "task": r["task"],
            "gold": r["gold"],
            "rang_gold": texts.index(r["gold"]) + 1 if r["gold"] in texts else None,
        }
        for i, x in enumerate(ranked, 1):
            row[f"macro_{i}"] = x["text"]
            row[f"score_{i}"] = round(x["score"], 4)
        rows.append(row)
    return pd.DataFrame(rows)


NOMS_TRAINING = {constant.NO_TRAINING: "", constant.LORA: "_lora", constant.FINE_TUNING: "_full"}


def nom_fichier(model_name, training=constant.NO_TRAINING):
    """'nvidia/Nemotron-3-Embed-8B-BF16' + LORA -> 'nvidia_Nemotron-3-Embed-8B-BF16_lora'
    (le mode d'entraînement dans le nom évite d'écraser les résultats du modèle de base)"""
    return re.sub(r"[^\w\-]+", "_", model_name).strip("_") + NOMS_TRAINING[training]


if __name__ == "__main__":
    dict_train, dict_eval, chunks_train, chunks_eval = load_dicts("../data/dataset_clean_mod.xlsx")
    chunks_eval_flat = flatten(chunks_eval)   # aligné avec eval_comp de classify_texts

    top_k  = [1, 3, 5, 10]
    alphas = [1.0, 0.9, 0.6]        # 1.0 = extraction seule (comportement actuel)

    list_models = [
        {
            #"model_name": "intfloat/multilingual-e5-large",
            #"model_name": "nvidia/Nemotron-3-Embed-8B-BF16",
            "model_name": "./models/model_4_nvidia/Nemotron-3-Embed-8B-BF16_bs64/checkpoint-85",
            #"model_name": "./models/nvidia_top_score/Nemotron-3-Embed-8B-BF16_bs64/checkpoint-84",
            "model_type": "embedding",
            "prefix_document": "passage: ",
            "prefix_query": "query: ",
            "training": constant.NO_TRAINING,
        },
        #{
            #"model_name": "intfloat/multilingual-e5-large",
            #"model_name": "nvidia/Nemotron-3-Embed-8B-BF16",
            #"model_name": "nvidia/Nemotron-3-Embed-8B-BF16",
         #   "model_name": "./models/nvidia_top_score/Nemotron-3-Embed-8B-BF16_bs64/checkpoint-84",
          #  "model_type": "embedding",
           # "prefix_document": "passage: ",
            #"prefix_query": "query: ",
            #"training": constant.NO_TRAINING,
        #},
    ]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    columns = (["Model_name", "Model_type", "Training", "Pseudo-vecteur", "Alpha"]
               + ["@" + str(k) + ": " for k in top_k])

    # scores.xlsx garde l'historique : les nouveaux résultats sont ajoutés, pas écrits par-dessus
    fichier_scores = os.path.join(RESULTS_DIR, "scores.xlsx")
    anciens_scores = pd.read_excel(fichier_scores) if os.path.exists(fichier_scores) else pd.DataFrame(columns=columns)

    benchmark = []
    for model in list_models:
        training = model.get("training", constant.NO_TRAINING)
        model_compute = Benchmark(
            model_name=model["model_name"], model_type=model["model_type"],
            training=training, trust_remote_code=False, dict_train=dict_train,
        )
        topk_sheets = {}  # un onglet Excel par config (pseudo-vecteur, alpha)
        for pseudo in (True, False):
            for alpha in alphas:
                output = model_compute.classify(
                    dict_train=dict_train,
                    dict_eval=dict_eval,
                    pseudo_embeddings=pseudo,
                    prefix_document=model["prefix_document"],
                    prefix_query=model["prefix_query"],
                    topk=max(top_k),
                    chunks_eval=chunks_eval_flat if alpha < 1.0 else None,
                    alpha=alpha,
                )
                metrics = model_compute.hits_at_k(output, ks=top_k)
                benchmark.append([model["model_name"], model["model_type"],
                                  NOMS_TRAINING[training].strip("_") or "aucun", str(pseudo), alpha] + metrics)
                topk_sheets[f"pseudo{'T' if pseudo else 'F'}_alpha{alpha}"] = topk_to_df(output, k=max(top_k))

        # Sauvegarde tout de suite (si le modèle suivant plante, rien n'est perdu)
        fichier_topk = os.path.join(RESULTS_DIR, nom_fichier(model["model_name"], training) + "_top10.xlsx")
        with pd.ExcelWriter(fichier_topk) as writer:
            for sheet, df_topk in topk_sheets.items():
                df_topk.to_excel(writer, sheet_name=sheet, index=False)
        pd.concat([anciens_scores, pd.DataFrame(benchmark, columns=columns)], ignore_index=True).to_excel(
            fichier_scores, index=False)
        print(f"Top 10 sauvegardé dans : {fichier_topk}")

        # Libère le modèle avant de charger le suivant (sinon deux 8B en mémoire en même temps)
        del model_compute
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(benchmark, columns=columns)
    df = df.sort_values("@1: ", ascending=False)
    print(tabulate(df, headers=df.columns))