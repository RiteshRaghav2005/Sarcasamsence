"""PART 2 - Emotion-aware signals (no downloads, no internet).

Turns raw text into numbers a model can use:
  * surface tone    : how cheerful the *wording* is
  * situation tone  : how unpleasant the *situation* described is
  * mismatch        : cheerful wording + unpleasant situation  => classic sarcasm
  * emotion probs   : 7-way emotion distribution
  * cue phrases     : 'yeah right', 'oh great', eye-roll emoji, #not ...
"""
import re
from .lexicon import POS, NEG, CTX, EMO, EMOTIONS, NEG_EMOTIONS

TOKEN = re.compile(r"[a-z']+")

CUE_PATTERNS = [
    ("eye-roll emoji", r"[\U0001F644\U0001F612\U0001F643\U0001F60F]"),
    ("sarcasm tag", r"(#not\b|#sarcasm|#sarcastic|/s\b)"),
    ("'yeah right'", r"\byeah,? right\b"),
    ("'oh great / wow ...'", r"\boh,? (great|wow|wonderful|fantastic|brilliant|joy|good|splendid|sure|please|yes)\b"),
    ("'thanks a lot'", r"\bthanks (a lot|for nothing)\b"),
    ("'just what I needed'", r"\bjust what i needed\b"),
    ("'nothing says / nothing like'", r"\bnothing (says|like)\b"),
    ("'because nothing/everyone'", r"\bbecause (nothing|everyone|obviously|waking|crowded)\b"),
    ("'sure, ...'", r"(^|\.\s)sure,|\boh sure\b"),
    ("'what a shocker / lovely ...'", r"\bwhat an? (shocker|lovely|fantastic|pleasure|surprise)\b"),
    ("'I love it when / how ...'", r"\bi (just |absolutely |really )?(love|adore|enjoy) (it when|how|being|getting|waiting|spending|when)\b"),
    ("'truly / totally'", r"\b(truly|totally|obviously|clearly)\b"),
    ("Hinglish 'wah/waah'", r"\bwaa?h\b"),
    ("ellipsis", r"\.\.\."),
    ("repeated !!", r"!{2,}"),
]
_CUES = [(n, re.compile(p, re.I)) for n, p in CUE_PATTERNS]


def _unique(seq):
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def extract(text: str) -> dict:
    low = text.lower()
    toks = TOKEN.findall(low)

    pos = _unique([w for w in toks if w in POS])
    neg = _unique([w for w in toks if w in NEG])
    ctx = _unique([w for w in toks if w in CTX and CTX[w] in NEG_EMOTIONS])

    cues = []
    for name, rx in _CUES:
        m = rx.search(text)
        if m:
            cues.append({"cue": name, "match": m.group(0).strip()})

    surface_pos = max(0.0, min(1.0, 0.6 * len(pos)) - min(1.0, 0.6 * len(neg)))
    situ_neg = min(1.0, 0.5 * len(ctx))

    return {
        "tokens": toks,
        "pos_words": pos,
        "neg_words": neg,
        "ctx_words": ctx,
        "cues": cues,
        "surface_pos": surface_pos,
        "situ_neg": situ_neg,
        "mismatch": surface_pos * situ_neg,
        "cue_score": min(1.0, 0.4 * len(cues)),
    }


def lexicon_emotions(sig: dict) -> dict:
    """7-way emotion distribution from word lists.
    Irony discount: cheerful words sitting inside an unpleasant situation are
    treated as *surface* tone, not the real feeling, so joy is reduced."""
    c = {e: 0.0 for e in EMOTIONS}
    for w in sig["tokens"]:
        if w in EMO:
            c[EMO[w]] += 1.0
        elif w in CTX:
            c[CTX[w]] += 0.8
        elif w in POS:
            c["joy"] += 0.6
    if sig["situ_neg"] > 0 and sig["pos_words"]:
        c["joy"] *= 0.25
    c["neutral"] = 0.6
    s = sum(c.values())
    return {e: round(c[e] / s, 4) for e in EMOTIONS}


FEATURE_NAMES = ["text_prob", "surface_pos", "situation_neg", "mismatch",
                 "cue_score", "emo_neg", "emo_mismatch", "knn_vote"]
# ablation groups used by the evaluation page
GROUPS = {
    "Text model only": [0],
    "+ Emotion & mismatch signals": [0, 1, 2, 3, 4, 5, 6],
    "+ Similar-example retrieval (full)": [0, 1, 2, 3, 4, 5, 6, 7],
}


def build_features(text_prob, sig, emo, knn_vote):
    emo_neg = sum(emo[e] for e in NEG_EMOTIONS)
    return [
        text_prob,
        sig["surface_pos"],
        sig["situ_neg"],
        sig["mismatch"],
        sig["cue_score"],
        emo_neg,
        sig["surface_pos"] * emo_neg,
        knn_vote,
    ]
