import random

import pandas as pd

import src.utils.constant as constant
import src.utils.sources as sources
from src.step.step import Step


class Triplets(Step):
    """Construit le jeu (ancre, positif, négatif) pour fine-tuner l'embedding en MNR,
    à partir des notes de Nemotron (1 / 0.5 / 0) sur le top 3 de l'embedding."""
    name = "Triplets"
    referentiel = None

    def process(self):
        # 2. Chargement : notes Nemotron + référentiel ROME
        df = sources.task_for_triplets()
        self.referentiel = sources.get_rome_macros()
        # LE sort un label anglais, les candidats sont en français : on traduit LE pour comparer
        self.en_to_fr = dict(zip(self.referentiel["libelle_macro_competence_en"].str.strip(),
                                 self.referentiel["libelle_macro_competence"].str.strip()))
        # toutes les macros, pour tirer un négatif au hasard hors du top 10
        self.macros = self.referentiel["libelle_macro_competence"].str.strip().tolist()
        # 3. Ancre : tâche seule et tâche + fenêtre de description
        df = self.build_anchors(df)
        # 4. Règles : (positif, [négatifs]) par tâche, ou rien
        df = self.apply_rules(df)
        # 5. Négatif aléatoire hors top 10 quand il n'y a pas de 0
        df = self.add_random_negatives(df)
        # 6. Écriture (via sources) — le dédoublonnage se fera au début du pipeline
        triplets = self.to_triplets(df)
        print(f"{len(df)} tâches gardées -> {len(triplets)} triplets")
        sources.save_triplets(triplets)

    # ---------- 6. Une ligne par triplet ----------

    @staticmethod
    def to_triplets(df):
        """Une ligne par tâche (liste de négatifs) -> une ligne par (ancre, positif, négatif)."""
        columns = ["sha512", "task", "rule", "anchor_task", "anchor_task_desc", "positive", "negatives"]
        triplets = df[columns].explode("negatives").rename(columns={"negatives": "negative"})
        return triplets.reset_index(drop=True)

    # ---------- 3. Ancre ----------

    def build_anchors(self, df):
        """Deux colonnes par tâche : la tâche seule, et seulement la fenêtre de description autour d'elle
        (la tâche n'est pas recopiée : on la recolle à l'entraînement si besoin)."""
        df["anchor_task"] = df["task"]
        df["anchor_task_desc"] = [self.context_window(str(d) if isinstance(d, str) else "", p)
                                  for d, p in zip(df["description"], df["position"])]
        return df

    def context_window(self, description, position):
        """Les 3000 premiers caractères si la tâche y est entièrement,
        sinon 3000 caractères centrés sur la tâche."""
        size = constant.CONTEXT_CHARS
        span = self.parse_position(position)
        if span is None or span[1] <= size: 
            return description[:size]
        center = (span[0] + span[1]) // 2
        start = max(0, min(center - size // 2, len(description) - size))
        return description[start:start + size]

    # ---------- 4. Règles ----------

    def apply_rules(self, df):
        """Ajoute rule / positive / negatives / needs_random à chaque tâche.
        Les tâches sans aucun 1 de Nemotron sont retirées."""
        le = df["libelle_macro_competence_en"].fillna("").astype(str).str.strip().map(self.en_to_fr)
        macros = [df[f"macro_{k}"].fillna("").astype(str).str.strip() for k in (1, 2, 3)]
        notes = [pd.to_numeric(df[f"semantic_association_valid_top{k}"], errors="coerce") for k in (1, 2, 3)]

        results = []
        for l, m1, m2, m3, n1, n2, n3 in zip(le, *macros, *notes):
            results.append(self.choose(l, [m1, m2, m3], [n1, n2, n3]))
        df[["rule", "positive", "negatives", "needs_random"]] = pd.DataFrame(results, index=df.index)
        print(df["rule"].value_counts(dropna=False).to_dict())
        return df[df["rule"] != "ecartee"].copy()

    @staticmethod
    def choose(le, macros, notes):
        """Une tâche -> (règle, positif, [négatifs], besoin d'un négatif aléatoire).
        le     : label LE traduit en FR (NaN si LE a inventé un label)
        macros : [macro_1, macro_2, macro_3]   (classement de l'embedding)
        notes  : [note_1, note_2, note_3]      (Nemotron : 1 / 0.5 / 0)"""
        # Règle 1 : LE + embedding + Nemotron d'accord sur le rang 1 -> les 2 autres sont négatifs, quelle que soit leur note
        if macros[0] == le and notes[0] == 1:
            negatives = [m for m in macros[1:] if m]
            return "regle_1", macros[0], negatives, not negatives

        # Règle 2 : les trois d'accord sur le rang 2 ou 3 -> 0 et 0.5 négatifs, les autres 1 ignorés
        for k in (1, 2):
            if macros[k] == le and notes[k] == 1:
                negatives = [m for j, (m, n) in enumerate(zip(macros, notes)) if j != k and n in (0, 0.5)]
                return "regle_2", macros[k], negatives, not negatives

        # Règle 3 : Nemotron seul -> positif = le 1 le mieux classé, négatifs = les 0 (0.5 et autres 1 ignorés)
        if 1 in notes:
            k = notes.index(1)
            negatives = [m for j, (m, n) in enumerate(zip(macros, notes)) if j != k and n == 0]
            return "regle_3", macros[k], negatives, not negatives

        return "ecartee", None, [], False

    # ---------- 5. Négatif aléatoire ----------

    def add_random_negatives(self, df):
        """Pour les tâches sans négatif : une macro tirée au hasard hors du top 10 de l'embedding.
        Graine fixe -> même tirage à chaque lancement."""
        rng = random.Random(constant.SEED)
        top10 = df[[f"macro_{k}" for k in range(1, 11)]].fillna("").astype(str)

        negatives = []
        for i, (needs, negs) in enumerate(zip(df["needs_random"], df["negatives"])):
            if needs:
                exclus = {m.strip() for m in top10.iloc[i]}
                negs = negs + [rng.choice([m for m in self.macros if m not in exclus])]
            negatives.append(negs)
        df["negatives"] = negatives
        return df

    @staticmethod
    def parse_position(position):
        """'[682, 768]' -> (682, 768) ; None si illisible."""
        try:
            start, end = (int(x) for x in str(position).strip("[] ").split(","))
            return start, end
        except ValueError:
            return None
