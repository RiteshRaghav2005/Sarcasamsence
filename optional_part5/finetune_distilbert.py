"""PART 5b (optional) - fine-tune DistilBERT on your sarcasm data. Best run on free Google Colab (GPU).

  1. Upload the whole project folder to Colab (or run locally if you have a GPU).
  2. Put big datasets (e.g. Kaggle 'News Headlines Sarcasm') into data/extra/ first.
  3.   !pip install torch transformers scikit-learn
       !python optional_part5/finetune_distilbert.py
  4. Download the folder models/sarcasm_distilbert and place it in the same spot on your laptop.
The app then shows a 'DistilBERT second opinion' and averages it with the fusion score.
NOTE: standard Hugging Face Trainer code; not run in the sandbox it was authored in (no internet there)."""
import os, sys, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.pipeline import load_dataset, MODELS_DIR
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments)

BASE = "distilbert-base-uncased"
OUT = os.path.join(MODELS_DIR, "sarcasm_distilbert")

texts, labels, _ = load_dataset(max_extra=20000)
order = list(range(len(texts))); random.Random(0).shuffle(order)
cut = int(0.9 * len(order))
tr, va = order[:cut], order[cut:]

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2)

class DS(torch.utils.data.Dataset):
    def __init__(self, idx):
        self.enc = tok([texts[i] for i in idx], truncation=True, max_length=96, padding=True)
        self.y = [int(labels[i]) for i in idx]
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        d = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        d["labels"] = torch.tensor(self.y[i]); return d

args = TrainingArguments(output_dir=os.path.join(MODELS_DIR, "_tmp"), num_train_epochs=3,
                         per_device_train_batch_size=32, learning_rate=3e-5,
                         save_strategy="no", report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=DS(tr))
trainer.train()

val = DS(va)
pred = trainer.predict(val).predictions.argmax(-1)
print(f"\nValidation accuracy: {(pred == np.array(val.y)).mean() * 100:.1f}%  on {len(va)} held-out examples")
trainer.save_model(OUT); tok.save_pretrained(OUT)
print("saved to", OUT)
