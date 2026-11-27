"""PART 3b - Turns numbers into a human sentence (no LLM needed)."""


def _q(words, n=3):
    return ", ".join(f"\u201c{w}\u201d" for w in words[:n])


def explain_text(label, prob, sig, top_emo, neighbors, vote, highlights):
    parts = []
    if label:
        if sig["pos_words"] and sig["ctx_words"]:
            parts.append(f"The wording sounds cheerful ({_q(sig['pos_words'])}) but the situation sounds "
                         f"unpleasant ({_q(sig['ctx_words'])}). That clash between tone and reality is "
                         f"the classic sign of sarcasm.")
        elif sig["cues"]:
            parts.append("Typical sarcasm cues were found: " + _q([c["match"] for c in sig["cues"]], 4) + ".")
        else:
            parts.append("The overall phrasing resembles known sarcastic examples, even though no single "
                         "obvious cue stands out.")
        if top_emo not in ("joy", "neutral"):
            parts.append(f"The underlying emotion looks like {top_emo}, not the happiness the words pretend to show.")
        if sig["cues"] and sig["pos_words"] and sig["ctx_words"]:
            parts.append("Extra cue(s): " + _q([c["match"] for c in sig["cues"]], 3) + ".")
    else:
        if sig["mismatch"] < 0.2:
            parts.append("The wording and the emotion agree, so there is no strong tone-versus-situation mismatch.")
        else:
            parts.append("There is a little mismatch in the wording, but not enough other evidence to call it sarcasm.")
        if top_emo != "neutral":
            parts.append(f"The emotion reads as {top_emo}, which fits the literal meaning of the sentence.")
    if neighbors:
        sarc = sum(n["label"] for n in neighbors)
        parts.append(f"{sarc} of the {len(neighbors)} most similar known examples were sarcastic.")
    return " ".join(parts)
