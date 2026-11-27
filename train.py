"""Rebuild the model from scratch (seed data + anything in data/extra + saved feedback).
    python train.py
"""
from engine import store
from engine.pipeline import SarcasmEngine

store.init()
ev = SarcasmEngine().train()
print(f"\nTrained on {ev['n']} examples in {ev['train_seconds']}s  {ev['counts']}\n")
print("Ablation (5-fold cross-validation):")
for r in ev["results"]:
    print(f"  {r['name']:38s} accuracy {r['accuracy']*100:5.1f}%   F1 {r['f1']*100:5.1f}%")
