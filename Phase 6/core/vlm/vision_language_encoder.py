# core/vlm/vision_language_encoder.py

import clip
import torch
import torch.nn.functional as F

class VisionLanguageEncoder:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self.model.eval()

    def encode_image(self, image_tensor):
        """Encode image to embedding (shape: [1, 512])"""
        with torch.no_grad():
            image_features = self.model.encode_image(image_tensor)
            image_features = F.normalize(image_features, dim=-1)
        return image_features

    def encode_text(self, text):
        """Encode text to embedding (shape: [1, 512])"""
        with torch.no_grad():
            text_tokens = clip.tokenize([text]).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features = F.normalize(text_features, dim=-1)
        return text_features

    def similarity(self, image_emb, text_emb):
        """Compute cosine similarity"""
        return (image_emb @ text_emb.T).squeeze()