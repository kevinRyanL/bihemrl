# core/hrl/llm_planner.py

from transformers import pipeline

class LLMPlanner:
    def __init__(self, model_name="google/flan-t5-large"):
        self.pipe = pipeline("text2text-generation", model=model_name)

    def decompose_instruction(self, instruction):
        prompt = f"Decompose this instruction into subgoals: '{instruction}'. Output as a numbered list."
        result = self.pipe(prompt, max_length=100)
        subgoals_text = result[0]['generated_text']
        subgoals = self._parse_subgoals(subgoals_text)
        return subgoals

    def _parse_subgoals(self, text):
        lines = text.strip().split('\n')
        subgoals = []
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                # Remove numbering
                subgoal = line.split('.', 1)[-1].split('-', 1)[-1].strip()
                if subgoal:
                    subgoals.append(subgoal)
        return subgoals