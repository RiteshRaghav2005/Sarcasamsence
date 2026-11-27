# SarcasmSense AI - Emotion-Aware Sarcasm Detection (100% offline)

A web app that decides whether a message is sarcastic by measuring the gap between
**what the words say** and **what the situation/emotion really is**.
It runs entirely on your computer: no internet, no API keys, no cloud.

---

## Quick start (3 steps)

1. **Install Python 3.9+** (python.org) if you do not have it.
2. **Windows:** double-click `run.bat`  |  **Mac/Linux:** run `./run.sh`
   (the first run installs 5 small packages, so it needs internet **once**).
3. Your browser opens at **http://127.0.0.1:5000**. Click an example chip and press Analyze.

Manual way: `pip install -r requirements.txt` then `python app.py`.

The first launch trains the model automatically (about 1 second). Check everything with `python tests/smoke_test.py`.

---

## The project is divided into 5 parts

| Part | What it is | Files |
|---|---|---|
| **1. Data** | 160 labelled starter examples (80 sarcastic, 80 genuine, with some Hinglish). You can add more. | `data/seed_examples.csv`, `data/extra/` |
| **2. Emotion signals** | Word lists + cue patterns. Measures cheerful wording, negative situation, their **mismatch**, a 7-way emotion profile, and cue phrases ("yeah right", eye-roll emoji, #not). | `engine/lexicon.py`, `engine/signals.py` |
| **3. Engine (the brain)** | TF-IDF classifier, local similar-example **retrieval (RAG-style)**, a **fusion model** that combines all signals, word-importance highlighting, and a plain-language explainer. | `engine/pipeline.py`, `engine/explain.py` |
| **4. Web app** | Flask server + futuristic dark UI: gauge, emotion radar, signal bars, highlighted words, pipeline-steps panel, batch CSV mode, history, evaluation page, feedback buttons, retrain. | `app.py`, `static/`, `engine/store.py` |
| **5. Optional upgrades** | Plug in a pretrained emotion transformer and/or a fine-tuned DistilBERT. The app auto-detects them. | `optional_part5/` |

Parts 1-4 are the complete working project. Part 5 is a bonus for later.

### How a message flows through the system

```
text -> cue scan + emotion signals -> TF-IDF classifier -> find 5 similar known examples
     -> fusion model (weighs 8 signals) -> word highlights -> explanation -> dashboard
```

The fusion model uses 8 numbers: text-model probability, cheerful wording, negative situation,
mismatch, cue strength, negative emotion, emotion-times-cheerfulness, and the similar-example vote.

---

## Honest results (please read before presenting)

Measured on the built-in 160 examples, 5-fold cross-validation (shown live on the **Evaluation** tab):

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

### Make it stronger (recommended before your demo)

1. Download a dataset, for example Kaggle **"News Headlines Dataset For Sarcasm Detection"**
   (JSON file) or a Reddit/Twitter sarcasm CSV with a text column and a 0/1 label column.
2. Drop the file into `data/extra/`. Supported: `.json` / `.jsonl` / `.csv` / `.tsv`
   (recognised columns: `text`/`headline`/`comment`/`tweet` and `label`/`is_sarcastic`).
3. Run `python train.py`, or press **Retrain** on the Evaluation tab.
   Up to 20,000 extra rows are used. Note that news headlines are formal, so also keep adding chat-style examples.
4. Extend the word lists in `engine/lexicon.py` with words from your own domain or language.

---

## Features checklist (for your report)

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

---

## Part 5 - optional stronger models

These need `pip install torch transformers` and internet **once** to download. After that they work offline.

* `python optional_part5/download_emotion_model.py` saves a pretrained emotion transformer.
* `optional_part5/finetune_distilbert.py` fine-tunes DistilBERT on your data (use free Google Colab GPU, then copy `models/sarcasm_distilbert/` back).

Restart the app and the status pill shows the new mode. If these folders are missing, the app simply keeps running in lite mode.
**These two scripts were written to the standard Hugging Face API but could not be run where this project was built (no internet there), so test them and expect to tweak a line or two.**

---

## Viva cheat-sheet

* **Problem:** sarcasm flips the literal meaning; plain sentiment analysis fails on it.
* **Idea:** compare surface tone with situation/emotion, and combine that with text patterns and similar past examples.
* **Why offline/local:** fast (milliseconds), private, free, works with no connection.
* **Why RAG-style retrieval:** evidence from similar labelled cases supports the verdict and is shown to the user.
* **Why fusion:** no single signal is reliable; a small model learns how much to trust each one (weights are shown).
* **Proof:** ablation chart on the Evaluation tab.
* **Limits:** small starter data, English-centred word lists, context-free single messages.

## Troubleshooting

* `python` not found on Windows: try `py app.py`, or reinstall Python and tick "Add to PATH".
* Port busy: set another port, e.g. `PORT=5050 python app.py` (Windows: `set PORT=5050` first).
* Want a clean start: delete `models/bundle.joblib` and `data/sarcasmsense.db`.
