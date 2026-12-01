import pandas as pd

import src.utils.constant as constant
import src.utils.sources as sources
from src.step.step import Step
from src.utils.task_repair import repair_tasks
from src.utils.verbs import starts_with_verb


class FormatTask(Step):
    """Tâches extraites (02_extracted) -> tâches propres prêtes pour l'embedding (03_tasks)."""
    name = "FormatTask"

    def process(self):
        df = sources.tasks_to_format()
        df = repair_tasks(df)         # répare les mots coupés, ne retire aucune ligne
        df = self.filter_tasks(df)
        df = self.remove_duplicates(df)
        sources.save_formatted_tasks(df)

    def filter_tasks(self, df):
        """Garde les vraies tâches : assez longues, plus d'un mot, et qui commencent par un verbe d'action."""
        task = df["task"].fillna("")
        filters = [
            (f"moins de {constant.MIN_TASK_LENGTH} caractères", task.str.len() >= constant.MIN_TASK_LENGTH),
            (f"moins de {constant.MIN_NBR_WORDS} mots", task.str.split().str.len() >= constant.MIN_NBR_WORDS),
            ("ne commence pas par un verbe", task.apply(starts_with_verb)),
        ]
        keep = pd.Series(True, index=df.index)
        print(f"Filtrage de {len(df)} tâches :")
        for reason, ok in filters:
            before = keep.sum()
            keep &= ok
            print(f"   - {before - keep.sum():7d} retirées ({reason})")
        print(f"   = {keep.sum()} tâches gardées")
        return df[keep].reset_index(drop=True)

    def remove_duplicates(self, df):
        """La même tâche dans la même offre (ex. les lignes « fusionne ») ; dans une autre offre, on la garde."""
        result = df.drop_duplicates(subset=["task", "description"]).reset_index(drop=True)
        print(f"Doublons : {len(df) - len(result)} retirés -> {len(result)} lignes, "
              f"{result['task'].nunique()} tâches différentes")
        return result
