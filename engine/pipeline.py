"""PART 3 - The brain: trains and runs the whole offline pipeline.

   text -> signals -> emotion -> TF-IDF classifier -> similar-example retrieval (RAG)
        -> fusion model -> word highlights -> explanation

Everything runs locally with scikit-learn. No internet, no API keys.
"""
import csv, glob, json, os, random, time
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from . import signals, store
from .lexicon import EMOTIONS, NEG_EMOTIONS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
BUNDLE = os.path.join(MODELS_DIR, "bundle.joblib")

TEXT_COLS = ("text", "headline", "comment", "tweet", "sentence", "content")
LABEL_COLS = ("label", "is_sarcastic", "sarcastic", "class")


# ------------------------------------------------------------------ data ----
def _read_extra_file(path):
    rows = []
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".json", ".jsonl"):
            with open(path, encoding="utf-8") as f:
                first = f.read(1); f.seek(0)
                items = json.load(f) if first == "[" else [json.loads(l) for l in f if l.strip()]
            for it in items:
                t = next((it[c] for c in TEXT_COLS if c in it), None)
                l = next((it[c] for c in LABEL_COLS if c in it), None)
                if t and l is not None:
                    rows.append((str(t), int(l)))
        elif ext in (".csv", ".tsv"):
            csv.field_size_limit(10_000_000)
            with open(path, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ","):
                    r = {k.lower().strip(): v for k, v in r.items() if k}
                    t = next((r[c] for c in TEXT_COLS if r.get(c)), None)
                    l = next((r[c] for c in LABEL_COLS if r.get(c) not in (None, "")), None)
                    if t and l is not None:
                        rows.append((t, int(float(l))))
    except Exception as e:
        print(f"[data] skipped {os.path.basename(path)}: {e}")
    return rows


def load_dataset(max_extra=20000):
    """seed CSV + any files you drop into data/extra/ + user feedback."""
    texts, labels, source = [], [], []
    with open(os.path.join(DATA_DIR, "seed_examples.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            texts.append(r["text"]); labels.append(int(r["label"])); source.append("seed")
    extra = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "extra", "*"))):
        extra += _read_extra_file(p)
    if len(extra) > max_extra:
        random.Random(1).shuffle(extra); extra = extra[:max_extra]
    for t, l in extra:
        texts.append(t); labels.append(l); source.append("extra")
    for t, l in store.feedback_rows():
        texts.append(t); labels.append(l); source.append("feedback")
    return texts, np.array(labels), source


# ------------------------------------------------------------- helpers ------
def _knn_loo(X, y, k=5, chunk=500):
    """Leave-one-out similar-example vote for every training row (no self-match)."""
    n = X.shape[0]
    votes = np.zeros(n)
    k = min(k, n - 1)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sims = (X[s:e] @ X.T).toarray()
        for i in range(s, e):
            sims[i - s, i] = -1.0
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        top = np.take_along_axis(sims, idx, axis=1)
        w = np.clip(top, 0, None) + 1e-6
        votes[s:e] = (w * y[idx]).sum(1) / w.sum(1)
    return votes


def _make_fusion():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def _cv(n_pos_neg_min):
    return StratifiedKFold(n_splits=max(2, min(5, n_pos_neg_min)), shuffle=True, random_state=42)


# -------------------------------------------------------------- engine ------
class SarcasmEngine:
    def __init__(self):
        self.ready = False
        self.hf_emotion = None
        self.hf_sarcasm = None
        self.hf_info = "not installed (optional, see README Part 5)"
        self._try_hf()

    # ---- optional Part 5 models --------------------------------------
    def _try_hf(self):
        try:
            from . import hf_optional
            self.hf_emotion, self.hf_sarcasm, self.hf_info = hf_optional.try_load(MODELS_DIR)
        except Exception as e:  # never break the core app
            self.hf_info = f"optional models unavailable ({type(e).__name__})"

    # ---- training ----------------------------------------------------
    def train(self):
        t0 = time.perf_counter()
        texts, y, source = load_dataset()
        cv = _cv(int(min(np.bincount(y))))

        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        X = vec.fit_transform(texts)

        p_text = cross_val_predict(LogisticRegression(C=4, max_iter=2000), X, y,
                                   cv=cv, method="predict_proba")[:, 1]
        knn = _knn_loo(X, y)

        F = []
        for t, pt, kv in zip(texts, p_text, knn):
            sig = signals.extract(t)
            F.append(signals.build_features(pt, sig, signals.lexicon_emotions(sig), kv))
        F = np.array(F)

        evals = []
        for name, cols in signals.GROUPS.items():
            p = cross_val_predict(_make_fusion(), F[:, cols], y, cv=cv, method="predict_proba")[:, 1]
            pred = (p >= 0.5).astype(int)
            evals.append({"name": name, "accuracy": round(float(accuracy_score(y, pred)), 4),
                          "f1": round(float(f1_score(y, pred)), 4)})

        fusion = _make_fusion().fit(F, y)
        text_model = LogisticRegression(C=4, max_iter=2000).fit(X, y)

        counts = {s: source.count(s) for s in ("seed", "extra", "feedback")}
        self.bundle = {
            "vec": vec, "X": X, "y": y, "texts": texts, "source": source,
            "text_model": text_model, "fusion": fusion,
            "eval": {"results": evals, "n": int(len(texts)), "counts": counts,
                     "train_seconds": round(time.perf_counter() - t0, 2),
                     "feature_names": signals.FEATURE_NAMES,
                     "weights": [round(float(w), 3) for w in fusion[-1].coef_[0]]},
        }
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(self.bundle, BUNDLE)
        self.ready = True
        return self.bundle["eval"]

    def load_or_train(self):
        if os.path.exists(BUNDLE):
            try:
                self.bundle = joblib.load(BUNDLE)
                self.ready = True
                return
            except Exception as e:
                print("[engine] saved model unreadable, retraining:", e)
        self.train()

    # ---- inference ---------------------------------------------------
    def _compute(self, text):
        b = self.bundle
        sig = signals.extract(text)
        emo_lex = signals.lexicon_emotions(sig)
        q = b["vec"].transform([text])
        p_text = float(b["text_model"].predict_proba(q)[0, 1])

        sims = (b["X"] @ q.T).toarray().ravel()
        k = min(5, len(sims))
        idx = np.argsort(-sims)[:k]
        w = np.clip(sims[idx], 0, None) + 1e-6
        vote = float((w * b["y"][idx]).sum() / w.sum())

        feats = signals.build_features(p_text, sig, emo_lex, vote)
        prob = float(b["fusion"].predict_proba(np.array([feats]))[0, 1])
        return {"sig": sig, "emo_lex": emo_lex, "p_text": p_text, "vote": vote,
                "idx": idx, "sims": sims, "prob": prob, "feats": feats}

    def analyze(self, text, explain=True):
        if not self.ready:
            raise RuntimeError("model not ready")
        text = text.strip()
        steps = []

        def tick(name, detail, t_start):
            steps.append({"name": name, "detail": detail,
                          "ms": round((time.perf_counter() - t_start) * 1000, 1)})

        t = time.perf_counter()
        sig = signals.extract(text)
        tick("Preprocess + cue scan", f"{len(sig['cues'])} cue(s), {len(sig['tokens'])} words", t)

        t = time.perf_counter()
        r = self._compute(text)
        tick("Classifier + retrieval + fusion",
             f"text-model {r['p_text']*100:.0f}% | similar-vote {r['vote']*100:.0f}%", t)

        prob = r["prob"]
        second = None
        if self.hf_sarcasm:
            try:
                t = time.perf_counter()
                second = float(self.hf_sarcasm(text))
                prob = 0.5 * prob + 0.5 * second
                tick("DistilBERT second opinion", f"{second*100:.0f}% sarcastic", t)
            except Exception:
                second = None

        t = time.perf_counter()
        emo, emo_src = r["emo_lex"], "lexicon"
        if self.hf_emotion:
            try:
                emo, emo_src = self.hf_emotion(text), "transformer"
            except Exception:
                pass
        top_emo = max(emo, key=emo.get)
        tick("Emotion read-out", f"{top_emo} ({emo_src})", t)

        label = int(prob >= 0.5)
        margin = abs(prob - 0.5) * 2
        confidence = "High" if margin > 0.6 else "Medium" if margin > 0.3 else "Low"

        neighbors = []
        for i, s in zip(r["idx"], r["sims"][r["idx"]]):
            if s > 0.05:
                neighbors.append({"text": self.bundle["texts"][i], "label": int(self.bundle["y"][i]),
                                  "sim": round(float(s), 2), "source": self.bundle["source"][i]})

        highlights = []
        if explain:
            t = time.perf_counter()
            highlights = self._occlusion(text, r["prob"], label)
            tick("Word-importance scan", f"{len(highlights)} words scored", t)

        from .explain import explain_text
        explanation = explain_text(label, prob, r["sig"], top_emo, neighbors, r["vote"], highlights)

        return {
            "text": text,
            "label": label,
            "verdict": "Sarcastic" if label else "Not sarcastic",
            "score": round(prob * 100, 1),
            "confidence": confidence,
            "emotion": {"top": top_emo, "probs": emo, "source": emo_src},
            "signals": {
                "text_model": round(r["p_text"], 3),
                "cheerful_wording": round(r["sig"]["surface_pos"], 3),
                "negative_situation": round(r["sig"]["situ_neg"], 3),
                "mismatch": round(r["sig"]["mismatch"], 3),
                "cue_strength": round(r["sig"]["cue_score"], 3),
                "similar_vote": round(r["vote"], 3),
            },
            "cues": r["sig"]["cues"],
            "pos_words": r["sig"]["pos_words"],
            "ctx_words": r["sig"]["ctx_words"],
            "highlights": highlights,
            "neighbors": neighbors,
            "explanation": explanation,
            "steps": steps,
            "second_opinion": second,
        }

    def _occlusion(self, text, base_prob, label):
        """Remove one word at a time; words whose removal moves the score most matter most."""
        words = text.split()
        if not words or len(words) > 60:
            return [{"word": w, "weight": 0.0} for w in words]
        drops = []
        for i in range(len(words)):
            rest = " ".join(words[:i] + words[i + 1:])
            if not rest.strip():
                drops.append(0.0); continue
            p2 = self._compute(rest)["prob"]
            drops.append(max(0.0, (base_prob - p2) if label else (p2 - base_prob)))
        m = max(drops) if drops else 0
        out = []
        for w, d in zip(words, drops):
            wt = (d / m) if m > 1e-6 else 0.0
            out.append({"word": w, "weight": round(wt if wt >= 0.2 else 0.0, 2)})
        return out

    # ---- info for the UI ---------------------------------------------
    def status(self):
        ev = self.bundle["eval"]
        return {"ready": self.ready, "examples": ev["n"], "counts": ev["counts"],
                "feedback_pending": store.feedback_count(), "optional_models": self.hf_info,
                "mode": "transformer-boosted" if (self.hf_sarcasm or self.hf_emotion) else "lite (fully offline)"}
