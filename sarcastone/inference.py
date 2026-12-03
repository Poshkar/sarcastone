"""Unified inference engine for SarcasTone.

Loads trained models and preprocessors, runs acoustic DSP + textual analysis,
and returns side-by-side Text-Only, Speech-Only, and Multimodal SarcasToneNet
predictions along with interpretable prosodic contours and mismatch diagnostics.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from sarcastone.config import ARTIFACTS_DIR, MODELS_DIR, SAMPLES_DIR, SAMPLE_RATE
from sarcastone.corpus import read_wav_mono
from sarcastone.models import SarcasToneNet, SpeechProsodyMLP
from sarcastone.prosody import ProsodyAnalysis, extract_prosody
from sarcastone.text_features import TextAnalysis, analyze_text_surface


class SarcasToneEngine:
    """Singleton-ready inference engine for SarcasTone."""

    def __init__(self) -> None:
        prep_path = MODELS_DIR / "preprocessors.pkl"
        if not prep_path.exists():
            raise FileNotFoundError(
                f"Model artifacts missing at {MODELS_DIR}. Run `python -m sarcastone.train` first."
            )

        with open(prep_path, "rb") as f:
            prep = pickle.load(f)

        self.tfidf = prep["tfidf"]
        self.svd = prep["svd"]
        self.hc_scaler = prep["hc_scaler"]
        self.audio_scaler = prep["audio_scaler"]
        self.text_clf = prep["text_clf"]

        self.speech_mlp = SpeechProsodyMLP(in_dim=prep["audio_dim"])
        self.speech_mlp.load_state_dict(
            torch.load(MODELS_DIR / "speech_mlp.pt", map_location="cpu", weights_only=True)
        )
        self.speech_mlp.eval()

        self.multi_net = SarcasToneNet(
            text_dim=prep["text_dense_dim"],
            audio_dim=prep["audio_dim"],
            affect_dim=4,
        )
        self.multi_net.load_state_dict(
            torch.load(MODELS_DIR / "sarcastone_net.pt", map_location="cpu", weights_only=True)
        )
        self.multi_net.eval()

    def analyze(self, text: str, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Dict[str, Any]:
        clean_text = (text or "").strip() or "That's just great."
        prosody: ProsodyAnalysis = extract_prosody(audio, sample_rate)
        txt: TextAnalysis = analyze_text_surface(clean_text)

        # Text representations
        tfidf_vec = self.tfidf.transform([clean_text])
        svd_vec = self.svd.transform(tfidf_vec)
        hc_scaled = self.hc_scaler.transform(txt.handcrafted_vector.reshape(1, -1))
        text_lr_in = np.hstack([tfidf_vec.toarray(), hc_scaled]).astype(np.float32)
        text_dense_in = np.hstack([svd_vec, hc_scaled]).astype(np.float32)

        # Audio representation
        audio_scaled = self.audio_scaler.transform(prosody.feature_vector.reshape(1, -1)).astype(np.float32)
        affect_in = np.array(
            [[txt.literal_valence, prosody.vocal_valence, prosody.vocal_arousal, prosody.vocal_tension]],
            dtype=np.float32,
        )

        # 1. Text-Only probability
        p_text = float(self.text_clf.predict_proba(text_lr_in)[0, 1])

        # 2. Speech-Only probability & 3. Multimodal SarcasToneNet
        with torch.no_grad():
            t_audio = torch.tensor(audio_scaled, dtype=torch.float32)
            t_text = torch.tensor(text_dense_in, dtype=torch.float32)
            t_affect = torch.tensor(affect_in, dtype=torch.float32)

            p_speech = float(torch.sigmoid(self.speech_mlp(t_audio))[0].item())
            out = self.multi_net(t_text, t_audio, t_affect)
            p_multi = float(torch.sigmoid(out["logits"])[0].item())
            alpha = out["alpha"][0].numpy()
            v_t_learned = float(out["v_t_pred"][0].item())
            v_a_learned = float(out["v_a_pred"][0].item())
            cos_dis = float(out["cos_dissonance"][0].item())

        # Compute transparent mismatch / contradiction index in [0, 1]
        # Strongest when literal wording is positive while vocal delivery is tense/negative
        valence_gap = max(0.0, txt.literal_valence - prosody.vocal_valence) / 2.0
        polarity_opposition = float(
            np.clip(max(0.0, txt.literal_valence * (-prosody.vocal_valence)) * 1.4, 0.0, 1.0)
        )
        mismatch_index = float(np.clip(0.55 * polarity_opposition + 0.30 * valence_gap + 0.15 * min(1.0, cos_dis), 0.0, 1.0))

        is_sarcastic = p_multi >= 0.5
        confidence = abs(p_multi - 0.5) * 2.0

        verdict_label = "Sarcastic" if is_sarcastic else "Sincere"
        if is_sarcastic and mismatch_index >= 0.35:
            regime = "Tone contradicts words"
            explanation = (
                f"The words read positively on paper, yet the delivery sits at {prosody.features['f0_mean_hz']:.0f} Hz "
                f"with a {prosody.features['pause_ratio']*100:.0f}% pause share and restrained pitch movement "
                f"({prosody.features['f0_range_hz']:.0f} Hz range), pulling the meaning into sarcasm."
            )
        elif is_sarcastic:
            regime = "Ironic emphasis"
            explanation = (
                f"Contrastive phrasing paired with deliberate pacing ({prosody.features['speaking_rate_sps']:.1f} syl/s) "
                f"and uneven syllable stress signals dry irony rather than literal approval."
            )
        elif txt.literal_valence < -0.15 and prosody.vocal_valence < 0.0:
            regime = "Sincere frustration"
            explanation = (
                f"The voice sounds tense, and the words themselves express clear dissatisfaction. "
                f"Because both channels point the same way, this reads as an earnest complaint."
            )
        else:
            regime = "Words and tone align"
            explanation = (
                f"Warm, open inflection ({prosody.features['f0_mean_hz']:.0f} Hz mean pitch) and steady pacing "
                f"({prosody.features['speaking_rate_sps']:.1f} syl/s) match the literal wording cleanly."
            )

        return {
            "text": clean_text,
            "verdict": {
                "is_sarcastic": is_sarcastic,
                "label": verdict_label,
                "regime": regime,
                "probability": round(p_multi, 4),
                "confidence": round(confidence, 4),
                "explanation": explanation,
            },
            "models": {
                "text_only": {
                    "probability": round(p_text, 4),
                    "prediction": "Sarcastic" if p_text >= 0.5 else "Sincere",
                },
                "speech_only": {
                    "probability": round(p_speech, 4),
                    "prediction": "Sarcastic" if p_speech >= 0.5 else "Sincere",
                },
                "multimodal": {
                    "probability": round(p_multi, 4),
                    "prediction": "Sarcastic" if p_multi >= 0.5 else "Sincere",
                },
            },
            "attribution": {
                "text_weight": round(float(alpha[0]), 4),
                "speech_weight": round(float(alpha[1]), 4),
                "mismatch_index": round(mismatch_index, 4),
                "literal_valence": txt.literal_valence,
                "vocal_valence": prosody.vocal_valence,
                "vocal_arousal": prosody.vocal_arousal,
                "vocal_tension": prosody.vocal_tension,
                "learned_text_valence": round(v_t_learned, 4),
                "learned_vocal_valence": round(v_a_learned, 4),
                "lexical_tokens": [{"word": w, "valence": v} for w, v in txt.dominant_sentiment_words],
            },
            "prosody": {
                "duration_sec": prosody.duration_sec,
                "f0_mean_hz": round(prosody.features["f0_mean_hz"], 1),
                "f0_std_hz": round(prosody.features["f0_std_hz"], 1),
                "f0_range_hz": round(prosody.features["f0_range_hz"], 1),
                "f0_slope": round(prosody.features["f0_slope_hz_per_sec"], 2),
                "energy_mean_db": round(prosody.features["energy_mean_db"], 1),
                "energy_range_db": round(prosody.features["energy_range_db"], 1),
                "speaking_rate_sps": round(prosody.features["speaking_rate_sps"], 2),
                "pause_ratio": round(prosody.features["pause_ratio"], 3),
                "pause_count": int(prosody.features["pause_count"]),
                "jitter_pct": round(prosody.features["jitter_local"] * 100.0, 2),
                "shimmer_pct": round(prosody.features["shimmer_local"] * 100.0, 2),
                "spectral_centroid_hz": round(prosody.features["spectral_centroid_hz"], 0),
                "spectral_tilt_db": round(prosody.features["spectral_tilt_db"], 2),
            },
            "contours": {
                "times_sec": prosody.times_sec,
                "waveform": prosody.waveform_envelope,
                "f0_hz": prosody.f0_contour_hz,
                "energy_db": prosody.energy_contour_db,
                "pauses": prosody.pause_regions,
                "stress_peaks_sec": prosody.stress_peaks_sec,
            },
        }


def load_showcase_samples() -> list[dict[str, Any]]:
    path = SAMPLES_DIR / "samples.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_eval_results() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "eval_results.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
