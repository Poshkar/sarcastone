"""Textual sentiment polarity, semantic cues, and Text-Only baseline features.

Separates:
  1. Literal Textual Sentiment Polarity (what the literal words convey at face value)
  2. Lexical / Pragmatic Contrast Cues (hyperbole markers, punctuation, negation)
  3. TF-IDF n-gram representation for the Text-Only Baseline classifier
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


POSITIVE_LEXICON: Dict[str, float] = {
    "great": 0.85, "wonderful": 0.90, "brilliant": 0.88, "lovely": 0.82,
    "fantastic": 0.92, "awesome": 0.88, "good": 0.65, "perfect": 0.90,
    "amazing": 0.90, "delightful": 0.85, "exciting": 0.82, "joy": 0.85,
    "nice": 0.62, "splendid": 0.86, "terrific": 0.88, "super": 0.78,
    "happier": 0.80, "happy": 0.82, "treat": 0.70, "glad": 0.72,
    "worth": 0.55, "bravo": 0.88, "marvelous": 0.90, "neat": 0.60,
    "best": 0.85, "love": 0.88, "fabulous": 0.88, "thrilling": 0.85,
    "healthy": 0.60, "genius": 0.80, "generous": 0.75, "groundbreaking": 0.85,
    "refreshing": 0.72, "lucky": 0.70, "fascinating": 0.75, "peachy": 0.68,
    "bargain": 0.65, "delighted": 0.86, "favorite": 0.78, "smoothly": 0.68,
    "cleanly": 0.65, "effortless": 0.76, "crystal": 0.60, "sunny": 0.70,
    "fresh": 0.62, "clear": 0.55, "calm": 0.58, "approved": 0.72,
    "celebratory": 0.80, "professional": 0.60, "simple": 0.45,
}

NEGATIVE_LEXICON: Dict[str, float] = {
    "unbearable": -0.92, "exhausted": -0.80, "broke": -0.75, "broken": -0.78,
    "stressful": -0.82, "crashed": -0.85, "lost": -0.70, "frustrating": -0.85,
    "terrible": -0.90, "impossible": -0.75, "delayed": -0.72, "delays": -0.72,
    "worried": -0.70, "headache": -0.76, "bothering": -0.68, "ugh": -0.75,
    "burnt": -0.68, "bitter": -0.65, "sadly": -0.78, "rained": -0.45,
    "wasted": -0.78, "dropping": -0.60, "hurts": -0.80, "stand": -0.40,
    "crazy": -0.58, "bad": -0.75, "aching": -0.74, "hate": -0.90,
    "cold": -0.45, "overwhelming": -0.78, "annoyed": -0.76, "zero": -0.55,
    "disappointed": -0.84, "noisy": -0.62, "slowing": -0.58, "dread": -0.82,
    "sluggish": -0.68, "missed": -0.68, "jammed": -0.72, "cancelled": -0.78,
    "failed": -0.82, "died": -0.75, "freezes": -0.68, "forgot": -0.60,
    "stuck": -0.65, "typo": -0.45, "gridlock": -0.70, "layover": -0.55,
    "flat": -0.42, "late": -0.55, "emergency": -0.62, "emergencies": -0.62,
    "spaghetti": -0.35, "unannounced": -0.45, "slower": -0.52,
}

NEGATIONS = {"not", "no", "never", "nobody", "nothing", "cannot", "can't", "won't", "don't", "isn't", "wasn't", "without"}
INTENSIFIERS = {"just", "so", "very", "totally", "completely", "really", "absolutely", "utterly", "truly", "extremely"}
IRONY_MARKERS = {
    "yeah right", "oh sure", "sure because", "of course", "no kidding",
    "clearly", "obviously", "oh please", "ah yes", "way to go", "just great",
    "just peachy", "oh joy", "oh neat", "oh super", "oh thrilling", "oh great",
    "right on cue", "what a treat", "couldn't be happier",
}


@dataclass
class TextAnalysis:
    text: str
    literal_valence: float       # [-1, +1] surface sentiment polarity
    positive_token_score: float
    negative_token_score: float
    irony_marker_score: float
    hyperbole_density: float
    has_contrast_cue: float
    handcrafted_vector: np.ndarray
    dominant_sentiment_words: List[Tuple[str, float]]


def analyze_text_surface(text: str) -> TextAnalysis:
    """Analyze literal textual sentiment and pragmatic irony/hyperbole cues."""
    clean = text.strip()
    lower = clean.lower()
    tokens = re.findall(r"[a-z']+", lower)

    pos_sum = 0.0
    neg_sum = 0.0
    hits: List[Tuple[str, float]] = []

    for i, tok in enumerate(tokens):
        prev_window = tokens[max(0, i - 2) : i]
        negated = any(w in NEGATIONS for w in prev_window)
        boosted = 1.25 if any(w in INTENSIFIERS for w in prev_window) else 1.0

        if tok in POSITIVE_LEXICON:
            val = POSITIVE_LEXICON[tok] * boosted
            if negated:
                # Phrases like "couldn't be happier" are actually hyperbolic positive!
                if "couldn't" in prev_window or "can't" in prev_window:
                    val *= 1.05
                else:
                    val *= -0.65
            if val >= 0:
                pos_sum += val
            else:
                neg_sum += abs(val)
            hits.append((tok, round(val, 3)))
        elif tok in NEGATIVE_LEXICON:
            val = NEGATIVE_LEXICON[tok] * boosted
            if negated:
                val *= -0.55
            if val < 0:
                neg_sum += abs(val)
            else:
                pos_sum += val
            hits.append((tok, round(val, 3)))

    # Surface literal valence balances positive vs negative lexical evidence
    raw_bal = (pos_sum - neg_sum) / max(1.0, (pos_sum + neg_sum) * 0.75 + 0.5)
    literal_valence = float(np.tanh(raw_bal * 1.4))

    # Pragmatic markers
    n_tok = max(1, len(tokens))
    irony_hits = sum(1 for phrase in IRONY_MARKERS if phrase in lower)
    irony_marker_score = float(min(1.0, irony_hits * 0.5))

    intensifier_count = sum(1 for t in tokens if t in INTENSIFIERS)
    hyperbole_density = float(min(1.0, intensifier_count / max(3, n_tok) * 2.5))

    has_contrast = 1.0 if any(m in lower for m in ("because", "again", "another", "right before", "right after", "only when")) else 0.0
    has_exclaim = 1.0 if "!" in clean else 0.0
    has_comma_pause = 1.0 if ("," in clean or ":" in clean or "..." in clean) else 0.0

    # Co-occurrence of positive and negative tokens in the same sentence is a strong contrast signal
    lexical_conflict = float(min(1.0, min(pos_sum, neg_sum) * 1.2))

    vec = np.array(
        [
            literal_valence,
            pos_sum,
            neg_sum,
            irony_marker_score,
            hyperbole_density,
            has_contrast,
            has_exclaim,
            has_comma_pause,
            lexical_conflict,
            float(n_tok) / 15.0,
        ],
        dtype=np.float32,
    )

    return TextAnalysis(
        text=clean,
        literal_valence=round(literal_valence, 4),
        positive_token_score=round(pos_sum, 3),
        negative_token_score=round(neg_sum, 3),
        irony_marker_score=round(irony_marker_score, 3),
        hyperbole_density=round(hyperbole_density, 3),
        has_contrast_cue=has_contrast,
        handcrafted_vector=vec,
        dominant_sentiment_words=hits[:6],
    )
