# core/llm/task_encoder.py

from transformers import AutoTokenizer, AutoModel
import torch

class LLMTaskEncoder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def encode(self, instruction: str) -> torch.Tensor:
        inputs = self.tokenizer(instruction, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1)
        return embeddings.squeeze(0)  # Shape: [384]