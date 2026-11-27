"""PART 5 (optional) - plug-in transformer models.

If you later download models into  models/emotion_hf  and/or
models/sarcasm_distilbert , the engine picks them up automatically.
If they are missing (or torch/transformers are not installed) the core
lite engine keeps working exactly as before.
"""
import os
from .lexicon import EMOTIONS


def _pipe(path):
    from transformers import pipeline
    return pipeline("text-classification", model=path, tokenizer=path, top_k=None, device=-1)


def try_load(models_dir):
    emo_dir = os.path.join(models_dir, "emotion_hf")
    sar_dir = os.path.join(models_dir, "sarcasm_distilbert")
    emotion = sarcasm = None
    info = []

    if os.path.isfile(os.path.join(emo_dir, "config.json")):
        pipe = _pipe(emo_dir)

        def emotion(text):
            out = pipe(text[:512])
            out = out[0] if isinstance(out[0], list) else out
            probs = {e: 0.0 for e in EMOTIONS}
            for o in out:
                k = o["label"].lower()
                if k in probs:
                    probs[k] = float(o["score"])
            s = sum(probs.values()) or 1.0
            return {k: round(v / s, 4) for k, v in probs.items()}
        info.append("emotion transformer loaded")

    if os.path.isfile(os.path.join(sar_dir, "config.json")):
        pipe2 = _pipe(sar_dir)

        def sarcasm(text):
            out = pipe2(text[:512])
            out = out[0] if isinstance(out[0], list) else out
            for o in out:
                if o["label"] in ("LABEL_1", "sarcastic", "SARCASTIC", "1"):
                    return float(o["score"])
            return 0.5
        info.append("DistilBERT sarcasm model loaded")

    return emotion, sarcasm, (", ".join(info) if info else "not installed (optional, see README Part 5)")
