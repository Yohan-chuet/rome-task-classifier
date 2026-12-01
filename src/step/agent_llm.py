import requests
import ctypes
import os
import pandas as pd
import re

from src.step.step import Step
from src.models.embedding_model import EmbeddingModel
import src.utils.constant as constant
import src.utils.sources as sources



class AgentLLM(Step):
    def __init__(self):
        self.name = "AgentLLM"
        self.reference = None

    def process(self):
        self.prevent_sleep()
        self.reference = sources.get_rome_macros()
        try:
            self.ask("TASK: ok\nCONTEXT: ok", max_tokens=1)
            df = sources.task_for_qwen()
            self.classify(df)
        finally:
            self.unload_llm()

    def unload_llm(self):
        requests.post(f"{constant.OLLAMA_URL}/api/generate", json={"model": constant.LLM_MODEL, "keep_alive": 0}, timeout=30)
        print("Qwen removed from the GPU")

    def prevent_sleep(self):
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000002)

    def classify(self, df):
        # save checkpoint in sources 
        macro_columns = self.find_columns(df, "macro")
        score_columns = self.find_columns(df, "score")
        tasks = df["tasks"]
        descriptions = df["descriptions"]

        candidates = self.candidates_per_task(df, tasks, macro_columns, score_columns)

        keys = list(zip(tasks, descriptions))
        answers = sources.load_checkpoint()

        self.ask_all(keys, candidates)

    def ask_qwen(self, task, description, macros):
        """Qwen's choices among the candidate macros (FR labels)."""
        answer = self.ask(self.build_prompt(task, description, macros), max_tokens=4000 if constant.THINKING else 200)
        numbers, not_a_task = self.parse_answer(answer, len(macros))
        choices = [macros[n - 1] for n in numbers]
        answer = {f"qwen_{i + 1}": c for i, c in enumerate(choices[:5])}
        answer.update(not_a_task=not_a_task, alert="" if choices else "réponse illisible : embedding seul")
        return answer
    
    def ask_all(self, keys, candidates):
        """Asks Qwen about every key, writing each answer to the checkpoint as soon as it arrives."""
        batch = []
        for n, (task, description) in enumerate(keys, 1):
            answer = self.ask_qwen(task, description, candidates[task][0])
            batch.append({"task": task, "description": description, **answer})
            if n % constant.CHECK_GPU_EVERY == 0 or n == len(keys):
                sources.save_qwen_checkpoint(pd.DataFrame(batch))
                batch = []
                print(f"  {n}/{len(keys)} tasks")

    def find_columns(self, df, prefix):
        return [c for c in df.columns if re.fullmatch(rf"{prefix}_\d+", str(c))]

    def candidates_per_task(self, df, tasks, macro_columns, score_columns):
        """task -> (candidate macros, their embedding scores), read from the embedding output."""
        macros, scores = df[macro_columns].values, df[score_columns].values
        candidates = {}
        for i, task in enumerate(tasks):
            if task and task not in candidates and isinstance(macros[i][0], str):
                candidates[task] = (list(macros[i]), list(scores[i]))
        return candidates


    def ask(self, user_prompt, max_tokens):
        """Sends one question to Ollama (temperature 0: always the same answer) and returns the answer text."""
        payload = {
            "model": constant.LLM_MODEL,
            "stream": False,
            "think": constant.THINKING,
            "messages": [{"role": "system", "content": constant.SYSTEM_PROMPT},
                         {"role": "user", "content": user_prompt}],
            "options": {"temperature": 0, "top_p": 1.0, "num_ctx": constant.NUM_CTX, "num_predict": max_tokens},
            "keep_alive": "60m",
        }
        if not constant.THINKING:
            payload["format"] = "json"
        response = requests.post(f"{constant.OLLAMA_URL}/api/chat", json=payload, timeout=900)
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

