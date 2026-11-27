"""PART 5a (optional) - needs internet ONCE. Saves a pretrained emotion model into models/emotion_hf.
    pip install torch transformers
    python optional_part5/download_emotion_model.py
After that the app uses it automatically (radar chart switches to 'transformer'). Works offline afterwards.
NOTE: written to the standard Hugging Face API; not tested in the sandbox it was authored in (no internet there)."""
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

NAME = "j-hartmann/emotion-english-distilroberta-base"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "emotion_hf")
AutoTokenizer.from_pretrained(NAME).save_pretrained(OUT)
AutoModelForSequenceClassification.from_pretrained(NAME).save_pretrained(OUT)
print("saved to", OUT)
