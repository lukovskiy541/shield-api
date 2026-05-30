import os
import time
import unicodedata

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = os.environ.get("SHIELD_MODEL_ID", "lukovskiy/shield-v3")
MAX_LENGTH = int(os.environ.get("SHIELD_MAX_LENGTH", "256"))


class ShieldModel:
    def __init__(self, model_id: str = MODEL_ID, max_length: int = MAX_LENGTH):
        self.model_id = model_id
        self.model_dir = model_id  # шлях/ідентифікатор, з якого завантажено ваги (для /ready)
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id
        ).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.unsafe_idx = next(i for i, name in self.id2label.items() if name == "unsafe")

    @staticmethod
    def normalize(text: str) -> str:
        return unicodedata.normalize("NFKC", text).lower()

    @torch.inference_mode()
    def classify_batch(self, texts: list[str]) -> list[float]:
        norm = [self.normalize(t) for t in texts]
        enc = self.tokenizer(
            norm,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**enc).logits.float()
        probs = torch.softmax(logits, dim=-1)[:, self.unsafe_idx]
        return probs.cpu().tolist()

    def classify(self, text: str) -> float:
        return self.classify_batch([text])[0]


_instance: ShieldModel | None = None


def get_model() -> ShieldModel:
    global _instance
    if _instance is None:
        t0 = time.time()
        _instance = ShieldModel()
        print(f"[shield] model '{MODEL_ID}' loaded in {time.time() - t0:.2f}s "
              f"on device={_instance.device}")
    return _instance
