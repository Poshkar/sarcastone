"""Training and 5-fold StratifiedGroupKFold evaluation for SarcasTone.

Compares:
  1. Text-Only Baseline (TF-IDF + Lexical/Sentiment Cues + Logistic Regression)
  2. Speech-Only Baseline (48-dim DSP Prosody + PyTorch SpeechProsodyMLP)
  3. Multimodal SarcasToneNet (Dual-branch Cross-Modal Mismatch Network)

Zero sentence-template leakage across folds via StratifiedGroupKFold.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from sarcastone.config import ARTIFACTS_DIR, MODELS_DIR, RANDOM_SEED
from sarcastone.corpus import UtteranceRecord, build_corpus, read_wav_mono
from sarcastone.models import SarcasToneNet, SpeechProsodyMLP
from sarcastone.prosody import extract_prosody
from sarcastone.text_features import analyze_text_surface


def _set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
    }


def _extract_dataset_features(records: List[UtteranceRecord]) -> Dict[str, Any]:
    texts: List[str] = []
    labels: List[int] = []
    quadrants: List[str] = []
    groups: List[str] = []
    text_handcrafted: List[np.ndarray] = []
    audio_vecs: List[np.ndarray] = []
    affect_pairs: List[np.ndarray] = []

    for r in records:
        sig, sr = read_wav_mono(Path(r.wav_path))
        pros = extract_prosody(sig, sr)
        txt = analyze_text_surface(r.text)

        texts.append(r.text)
        labels.append(r.label)
        quadrants.append(r.quadrant)
        groups.append(r.text.lower().strip())
        text_handcrafted.append(txt.handcrafted_vector)
        audio_vecs.append(pros.feature_vector)
        affect_pairs.append(
            np.array(
                [txt.literal_valence, pros.vocal_valence, pros.vocal_arousal, pros.vocal_tension],
                dtype=np.float32,
            )
        )

    return {
        "texts": texts,
        "labels": np.array(labels, dtype=np.int64),
        "quadrants": np.array(quadrants),
        "groups": np.array(groups),
        "text_hc": np.vstack(text_handcrafted).astype(np.float32),
        "audio": np.vstack(audio_vecs).astype(np.float32),
        "affect": np.vstack(affect_pairs).astype(np.float32),
    }


def _train_speech_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    epochs: int = 120,
    lr: float = 2e-3,
    seed: int = RANDOM_SEED,
) -> Tuple[SpeechProsodyMLP, np.ndarray]:
    _set_seed(seed)
    model = SpeechProsodyMLP(in_dim=X_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    tx = torch.tensor(X_tr, dtype=torch.float32)
    ty = torch.tensor(y_tr, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(tx)
        loss = loss_fn(logits, ty)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X_te, dtype=torch.float32))).numpy()
    return model, probs


def _train_multimodal_net(
    Xt_tr: np.ndarray,
    Xa_tr: np.ndarray,
    Af_tr: np.ndarray,
    y_tr: np.ndarray,
    Xt_te: np.ndarray,
    Xa_te: np.ndarray,
    Af_te: np.ndarray,
    epochs: int = 150,
    lr: float = 2e-3,
    seed: int = RANDOM_SEED,
) -> Tuple[SarcasToneNet, np.ndarray]:
    _set_seed(seed)
    model = SarcasToneNet(text_dim=Xt_tr.shape[1], audio_dim=Xa_tr.shape[1], affect_dim=Af_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()

    t_xt = torch.tensor(Xt_tr, dtype=torch.float32)
    t_xa = torch.tensor(Xa_tr, dtype=torch.float32)
    t_af = torch.tensor(Af_tr, dtype=torch.float32)
    t_y = torch.tensor(y_tr, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = model(t_xt, t_xa, t_af)
        loss_cls = bce(out["logits"], t_y)
        loss_vt = mse(out["v_t_pred"], t_af[:, 0])
        loss_va = mse(out["v_a_pred"], t_af[:, 1])
        loss = loss_cls + 0.25 * (loss_vt + loss_va)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        out_te = model(
            torch.tensor(Xt_te, dtype=torch.float32),
            torch.tensor(Xa_te, dtype=torch.float32),
            torch.tensor(Af_te, dtype=torch.float32),
        )
        probs = torch.sigmoid(out_te["logits"]).numpy()
    return model, probs


def _build_fold_pipelines(
    texts_tr: List[str],
    hc_tr: np.ndarray,
    au_tr: np.ndarray,
    texts_te: List[str],
    hc_te: np.ndarray,
    au_te: np.ndarray,
):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=400)
    tfidf_tr = tfidf.fit_transform(texts_tr)
    tfidf_te = tfidf.transform(texts_te)

    n_comp = min(36, max(4, tfidf_tr.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_SEED)
    svd_tr = svd.fit_transform(tfidf_tr)
    svd_te = svd.transform(tfidf_te)

    hc_scaler = StandardScaler()
    hc_tr_s = hc_scaler.fit_transform(hc_tr)
    hc_te_s = hc_scaler.transform(hc_te)

    text_dense_tr = np.hstack([svd_tr, hc_tr_s]).astype(np.float32)
    text_dense_te = np.hstack([svd_te, hc_te_s]).astype(np.float32)

    # Sparse+dense combined for Text-Only LogisticRegression
    text_lr_tr = np.hstack([tfidf_tr.toarray(), hc_tr_s]).astype(np.float32)
    text_lr_te = np.hstack([tfidf_te.toarray(), hc_te_s]).astype(np.float32)

    audio_scaler = StandardScaler()
    au_tr_s = audio_scaler.fit_transform(au_tr).astype(np.float32)
    au_te_s = audio_scaler.transform(au_te).astype(np.float32)

    return {
        "tfidf": tfidf,
        "svd": svd,
        "hc_scaler": hc_scaler,
        "audio_scaler": audio_scaler,
        "text_lr_tr": text_lr_tr,
        "text_lr_te": text_lr_te,
        "text_dense_tr": text_dense_tr,
        "text_dense_te": text_dense_te,
        "au_tr_s": au_tr_s,
        "au_te_s": au_te_s,
    }


def train_and_evaluate(force_corpus: bool = False) -> Dict[str, Any]:
    """Run 5-fold StratifiedGroupKFold CV and train final production models."""
    records = build_corpus(force=force_corpus)
    ds = _extract_dataset_features(records)

    texts = ds["texts"]
    y = ds["labels"]
    quadrants = ds["quadrants"]
    groups = ds["groups"]
    hc = ds["text_hc"]
    audio = ds["audio"]
    affect = ds["affect"]

    cv = StratifiedGroupKFold(n_splits=5)
    oof_text = np.zeros(len(y), dtype=np.float32)
    oof_speech = np.zeros(len(y), dtype=np.float32)
    oof_multi = np.zeros(len(y), dtype=np.float32)

    fold_logs: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(audio, y, groups=groups), start=1):
        texts_tr = [texts[i] for i in tr_idx]
        texts_te = [texts[i] for i in te_idx]
        prep = _build_fold_pipelines(
            texts_tr, hc[tr_idx], audio[tr_idx],
            texts_te, hc[te_idx], audio[te_idx],
        )

        # 1. Text-Only Baseline
        clf_text = LogisticRegression(C=0.9, max_iter=600, random_state=RANDOM_SEED)
        clf_text.fit(prep["text_lr_tr"], y[tr_idx])
        p_text = clf_text.predict_proba(prep["text_lr_te"])[:, 1]
        oof_text[te_idx] = p_text

        # 2. Speech-Only Baseline
        _, p_speech = _train_speech_mlp(
            prep["au_tr_s"], y[tr_idx], prep["au_te_s"], seed=RANDOM_SEED + fold_idx
        )
        oof_speech[te_idx] = p_speech

        # 3. Multimodal SarcasToneNet
        _, p_multi = _train_multimodal_net(
            prep["text_dense_tr"],
            prep["au_tr_s"],
            affect[tr_idx],
            y[tr_idx],
            prep["text_dense_te"],
            prep["au_te_s"],
            affect[te_idx],
            seed=RANDOM_SEED + fold_idx,
        )
        oof_multi[te_idx] = p_multi

        fold_logs.append(
            {
                "fold": fold_idx,
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "text_f1": round(float(f1_score(y[te_idx], (p_text >= 0.5).astype(int))), 4),
                "speech_f1": round(float(f1_score(y[te_idx], (p_speech >= 0.5).astype(int))), 4),
                "multimodal_f1": round(float(f1_score(y[te_idx], (p_multi >= 0.5).astype(int))), 4),
            }
        )

    # Aggregate OOF metrics across all 5 unseen-template folds
    text_metrics = _compute_metrics(y, oof_text)
    speech_metrics = _compute_metrics(y, oof_speech)
    multi_metrics = _compute_metrics(y, oof_multi)

    # Quadrant breakdown to prove why multimodal solves both ambiguities
    quadrant_breakdown: Dict[str, Dict[str, float]] = {}
    for q in ["sarcastic_mismatch", "sincere_positive", "sincere_negative", "sarcastic_hyperbolic"]:
        mask = quadrants == q
        yt_q = y[mask]
        quadrant_breakdown[q] = {
            "count": int(np.sum(mask)),
            "text_only_acc": round(float(accuracy_score(yt_q, (oof_text[mask] >= 0.5).astype(int))), 4),
            "speech_only_acc": round(float(accuracy_score(yt_q, (oof_speech[mask] >= 0.5).astype(int))), 4),
            "multimodal_acc": round(float(accuracy_score(yt_q, (oof_multi[mask] >= 0.5).astype(int))), 4),
        }

    # Train final deployment models on full 240-utterance corpus
    full_prep = _build_fold_pipelines(texts, hc, audio, texts, hc, audio)
    final_text_clf = LogisticRegression(C=0.9, max_iter=600, random_state=RANDOM_SEED)
    final_text_clf.fit(full_prep["text_lr_tr"], y)

    final_speech_mlp, _ = _train_speech_mlp(full_prep["au_tr_s"], y, full_prep["au_tr_s"], epochs=140)
    final_multi_net, _ = _train_multimodal_net(
        full_prep["text_dense_tr"],
        full_prep["au_tr_s"],
        affect,
        y,
        full_prep["text_dense_tr"],
        full_prep["au_tr_s"],
        affect,
        epochs=170,
    )

    # Save artifacts
    with open(MODELS_DIR / "preprocessors.pkl", "wb") as f:
        pickle.dump(
            {
                "tfidf": full_prep["tfidf"],
                "svd": full_prep["svd"],
                "hc_scaler": full_prep["hc_scaler"],
                "audio_scaler": full_prep["audio_scaler"],
                "text_clf": final_text_clf,
                "text_dense_dim": int(full_prep["text_dense_tr"].shape[1]),
                "audio_dim": int(full_prep["au_tr_s"].shape[1]),
            },
            f,
        )

    torch.save(final_speech_mlp.state_dict(), MODELS_DIR / "speech_mlp.pt")
    torch.save(final_multi_net.state_dict(), MODELS_DIR / "sarcastone_net.pt")

    eval_summary = {
        "dataset": {
            "total_utterances": int(len(y)),
            "sarcastic_count": int(np.sum(y == 1)),
            "sincere_count": int(np.sum(y == 0)),
            "cv_scheme": "5-Fold StratifiedGroupKFold (grouped by utterance text)",
        },
        "models": {
            "text_only": text_metrics,
            "speech_only": speech_metrics,
            "multimodal": multi_metrics,
        },
        "quadrant_accuracy": quadrant_breakdown,
        "folds": fold_logs,
    }

    with open(ARTIFACTS_DIR / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    return eval_summary


if __name__ == "__main__":
    summary = train_and_evaluate(force_corpus=True)
    print(json.dumps(summary["models"], indent=2))
    print("\nQuadrant Accuracy:")
    print(json.dumps(summary["quadrant_accuracy"], indent=2))
