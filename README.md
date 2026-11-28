# SarcasmSense AI - Emotion-Aware Sarcasm Detection 


## The project is divided into 5 parts

| Part | What it is | Files |
|---|---|---|
| **1. Data** | 160 labelled starter examples (80 sarcastic, 80 genuine, with some Hinglish). You can add more. | `data/seed_examples.csv`, `data/extra/` |
| **2. Emotion signals** | Word lists + cue patterns. Measures cheerful wording, negative situation, their **mismatch**, a 7-way emotion profile, and cue phrases ("yeah right", eye-roll emoji, #not). | `engine/lexicon.py`, `engine/signals.py` |
| **3. Engine (the brain)** | TF-IDF classifier, local similar-example **retrieval (RAG-style)**, a **fusion model** that combines all signals, word-importance highlighting, and a plain-language explainer. | `engine/pipeline.py`, `engine/explain.py` |
| **4. Web app** | Flask server + futuristic dark UI: gauge, emotion radar, signal bars, highlighted words, pipeline-steps panel, batch CSV mode, history, evaluation page, feedback buttons, retrain. | `app.py`, `static/`, `engine/store.py` |
| **5. Optional upgrades** | Plug in a pretrained emotion transformer and/or a fine-tuned DistilBERT. The app auto-detects them. | `optional_part5/` |



## Results 

| Setup | Accuracy |
|---|---|
| Text model only | about 62% |
| + emotion and mismatch signals | about 83% |
| + similar-example retrieval | about 83% |

* The jump from 62% to 83% is the project's main result: **adding emotion/mismatch signals helps a lot**.
* Retrieval adds **nothing measurable on 160 examples**, because there is too little data to retrieve from.
  It becomes useful once you add a bigger dataset (see below). Say this openly in your viva; it is a real finding.
* The word lists were written by looking at examples of this style, so the cross-validation number is **optimistic**.
  On 20 brand-new sentences written afterwards the system got 18 correct. That sample is very small, so treat it as a sanity check, not proof.
* Sarcasm depends on context and culture. A single short message can be ambiguous even for humans.

## Features 

- Text input with sarcasm verdict and 0-100% score, plus confidence level
- Emotion detection (7 emotions) shown as an animated radar chart
- Tone-versus-situation **mismatch** analysis (the "emotion-aware" idea)
- Sarcasm cue detection (phrases, emoji, hashtags, Hinglish "wah/waah")
- Local **RAG-style retrieval** of similar labelled examples
- **Fusion model** with visible learned weights
- Word-importance highlighting (remove each word and see how the score changes)
- Plain-language explanation, no LLM needed
- "Pipeline steps" panel with timing for each stage (usually a few milliseconds in total)
- Batch mode: paste lines or load .txt/.csv, then download results as CSV
- History page (SQLite)
- **Self-learning**: Yes/No feedback buttons, then retrain with your corrections
- **Evaluation page**: ablation chart that proves each component helps
- Works fully offline

---

## Folder map

```
SarcasmSense/
├── app.py                  # Part 4: web server
├── train.py                # rebuild the model from the command line
├── run.bat / run.sh        # one-click start
├── requirements.txt
├── engine/
│   ├── lexicon.py          # Part 2: word lists (edit me!)
│   ├── signals.py          # Part 2: cues, mismatch, emotion, features
│   ├── pipeline.py         # Part 3: training + inference + retrieval + fusion
│   ├── explain.py          # Part 3: explanation sentences
│   ├── store.py            # Part 4: SQLite history and feedback
│   └── hf_optional.py      # Part 5: auto-loads optional transformer models
├── data/
│   ├── seed_examples.csv   # Part 1: starter data
│   └── extra/              # drop your datasets here
├── static/                 # index.html, style.css, app.js (no CDN, works offline)
├── optional_part5/         # download/fine-tune scripts for stronger models
├── models/                 # trained model is saved here automatically
└── tests/smoke_test.py
```

