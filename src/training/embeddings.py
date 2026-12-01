from sentence_transformers import SentenceTransformer
import string
import os
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers import SentenceTransformerTrainingArguments
from sentence_transformers.base.sampler import BatchSamplers
from sentence_transformers import SentenceTransformerTrainer
from datasets import Dataset
from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
import numpy as np
import torch
import src.utils.constant as constant
from peft import LoraConfig


class Training:
    def __init__(self, model_name, batchsize=64, trust_remote_code=False, training=constant.FINE_TUNING):
        """Initialiser le multivector training class"""
        self.model = SentenceTransformer(
            model_name, 
            trust_remote_code=trust_remote_code, 
            model_kwargs={"torch_dtype": "auto"}, 
            processor_kwargs={"model_max_length": 8192}
        )
    
        self.batchsize = batchsize
        self.model_name = model_name
        self.training = training
        
        # CORRECTION : On ne crée plus la loss ici car LoRA va modifier le modèle plus tard.
        self.loss = None

    def train(self, dict_train):
        """Train le modèle"""
        # Convertion du dictionnaire en Dataset Huggingface
        train_comp, train_macro = [], []
        for key, value in dict_train.items() :
            for v in value:
                train_comp.append(v)
                train_macro.append(key)
        dataset = Dataset.from_dict({"question": train_comp, "passage_text": train_macro})
        dict_dataset = dataset.train_test_split(test_size=0.2)

        # On build l'evaluateur
        corpus, queries, relevant_docs, passage_to_id = {}, {}, {}, {}

        # Pour toutes les questions/passage dans le dataset d'évaluation
        for idx, row in enumerate(dict_dataset["test"]):
            if row["passage_text"] not in passage_to_id:                            # Si le passage n'est pas dans le dictionnaire d'ID
                passage_to_id[row["passage_text"]] = f"p{len(passage_to_id)}"       # Un ID est donné au passage
                corpus[passage_to_id[row["passage_text"]]] = row["passage_text"]    # Le corpus à l'ID ci-dessus est le passage (str)
            if idx < 500:                                                           # Pour les 500 premiers passages
                queries[f"q{idx}"] = row["question"]                                # On save la question (query)
                relevant_docs[f"q{idx}"] = {passage_to_id[row["passage_text"]]}     # Et le document (referentiel) qui est utile

        # Dans le fond, pour les 500 premières queries, on check tous les passages pour le document (relevant_docs) qui est associé
        dev_evaluator = InformationRetrievalEvaluator(
            queries=queries,
            corpus=corpus,
            relevant_docs=relevant_docs,
            name="rome-dev",
            batch_size=16,
            query_prompt="query: ",
            corpus_prompt="passage: ",
        )
        if self.training == constant.LORA:
            lora_config = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules="all-linear",
                bias="none",
                task_type="FEATURE_EXTRACTION",
            )
            self.model.add_adapter(lora_config) 
        
        self.loss = CachedMultipleNegativesRankingLoss(
            model=self.model,
            mini_batch_size=16,
        )


        # Définition du modèle
        model_dirs = len(os.listdir("models/"))
        model_path = "models/model_" + str(model_dirs) + "_" + str(self.model_name) + "_bs" + str(self.batchsize)
        training_args = SentenceTransformerTrainingArguments(
            output_dir=model_path,
            num_train_epochs=1,
            per_device_train_batch_size=128,
            per_device_eval_batch_size=16,
            learning_rate=1e-4,
            warmup_steps=0.05,
            prompts={"question": "query: ", "passage_text": "passage: "},
            fp16=False,
            bf16=True,
            batch_sampler=BatchSamplers.NO_DUPLICATES,

            # Eval et save alignés (obligatoire pour load_best_model_at_end)
            eval_strategy="steps",
            eval_steps=0.1,
            save_strategy="steps",
            save_steps=0.1,                 # = eval_steps (ou un multiple)
            save_total_limit=2,

            load_best_model_at_end=True,
            metric_for_best_model="eval_rome-dev_cosine_accuracy@1",
            greater_is_better=True,
        )
        trainer = SentenceTransformerTrainer(
            model=self.model,
            args=training_args,
            train_dataset=dict_dataset["train"],
            loss=self.loss,
            evaluator=dev_evaluator,
        )
        trainer.train()

        print("Training done...")


class Model:
    def __init__(self, model_name, trust_remote_code=False, batchsize=64, training=constant.NO_TRAINING, dict_train=None,
                 batch_encode=32):
        """Loader le modèle qu'on souhaite benchmark.
        batchsize sert au nom du dossier d'entraînement ; batch_encode = taille des lots à l'encodage
        (32 laisse de la marge sur la 3090 avec un modèle 8B)."""
        self.batchsize = batchsize
        self.batch_encode = batch_encode
        self._cache = {}  # (préfixe, textes) -> embeddings : chaque texte n'est encodé qu'une fois par modèle
        if training == constant.NO_TRAINING:
            self.model = SentenceTransformer(model_name, trust_remote_code=trust_remote_code)
        elif training == constant.LORA:
            trainer = Training(model_name, batchsize, trust_remote_code, training=constant.LORA)
            trainer.train(dict_train)
            self.model = trainer.model
        elif training == constant.FINE_TUNING:
            trainer = Training(model_name, batchsize, trust_remote_code, training=constant.FINE_TUNING)
            trainer.train(dict_train)
            self.model = trainer.model

    def __prepend_texts(self, texts: list, prefix: str):
        """Appliquer un prefix au texte pour satisfaire les demandes des modèles"""
        return [prefix + str(t) for t in texts]

    def get_embedding(self, texts: list, prefix: str):
        """Inférer le dataset donné et normalise les embeddings.
        Gardé en cache : le benchmark redemande les mêmes textes pour chaque alpha / pseudo-vecteur,
        les réencoder à chaque fois prenait du temps et fragmentait la mémoire GPU (OOM)."""
        cle = (prefix, tuple(map(str, texts)))
        if cle not in self._cache:
            self._cache[cle] = self.model.encode(self.__prepend_texts(texts=texts, prefix=prefix),
                                                 batch_size=self.batch_encode, normalize_embeddings=True,
                                                 show_progress_bar=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # rend la mémoire réservée par PyTorch après chaque encodage
        return self._cache[cle]

    def get_pseudo_embedding(self, macro_comp_mapping: dict, prefix: str):
        """Créer les pseudo_embeddings pour le modèle d'embedding 'classic'"""
        # On récupère tous les texts, on les infère d'une shot (plus rapide) et on garde un dictionnaire d'association
        texts = [item for sublist in macro_comp_mapping.values() for item in sublist]
        text_embeddings = self.get_embedding(texts=texts, prefix=prefix)
        text_embeddings_dict = dict(zip(texts, text_embeddings))

        # Construction des pseudos vecteurs, pour chaque macro, on récupère les 40 premières compétences et on vient faire le mean dessus (vecteur moyen)
        out = []
        for macro in macro_comp_mapping.keys():
            comp = macro_comp_mapping[macro][:40]
            emb = list(map(text_embeddings_dict.get, comp))
            out.append(np.array(emb).mean(axis=0))
        out = out / np.linalg.norm(out, axis=1, keepdims=True)
        return out

    def classify_texts(self, dict_train=None, dict_eval=None, chunks_eval=None,
                    alpha=0.7, pseudo_embeddings=False,
                    prefix_document="passage: ", prefix_query="query: ", topk=50):
        macros = list(dict_train.keys())
        eval_comp, eval_macro = [], []
        for key, value in dict_eval.items():
            for v in value:
                eval_comp.append(v)
                eval_macro.append(key)

        referential = list(dict_train.keys())
        if not pseudo_embeddings:
            embeddings = self.get_embedding(referential, prefix_document)
        else:
            embeddings = self.get_pseudo_embedding(dict_train, prefix_document)

        # Embeddings des extractions
        query_embeddings = self.get_embedding(eval_comp, prefix_query)
        sim_ext = self.model.similarity(query_embeddings, embeddings)

        similarity = sim_ext
        if chunks_eval is not None:
            # chunks_eval : liste alignée avec eval_comp (un chunk par extraction)
            # Sans chunk (NaN / vide) -> alpha forcé à 1 : on garde seulement sim_ext
            valid_idx = [i for i, c in enumerate(chunks_eval) if isinstance(c, str) and c.strip()]
            if valid_idx:
                chunk_embeddings = self.get_embedding([chunks_eval[i] for i in valid_idx], prefix_query)
                sim_chunk = self.model.similarity(chunk_embeddings, embeddings).to(sim_ext.device)
                rows = torch.tensor(valid_idx, device=sim_ext.device)
                similarity = sim_ext.clone()
                similarity[rows] = alpha * sim_ext[rows] + (1 - alpha) * sim_chunk

        k = min(topk, similarity.shape[1])
        scores, idx = torch.topk(similarity, k=k)

        # Si nos tensors sont sur GPU, on les ramène et on convertie en numpy sur CPU
        if "cuda" in str(scores.device):
            scores = scores.cpu().numpy()
            idx = idx.cpu().numpy()
        else:
            scores = scores.numpy()
            idx = idx.numpy()

        # Return une liste de dictionnaires au format : {"text": ... ; "gold": ... ; "ranked": ...}
        output = []
        for task, gold, row_idx, row_scores in zip(eval_comp, eval_macro, idx, scores):
                ranked = [{"text": macros[j], "score": float(s)} for j, s in zip(row_idx, row_scores)]
                output.append({"task": task, "gold": gold, "ranked": ranked})
        return output