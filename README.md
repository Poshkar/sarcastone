# SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody

**SarcasTone** is a multimodal spoken-language pragmatics system that detects sarcasm by jointly analyzing **what a speaker says** (literal text sentiment & semantic cues) and **how they say it** (speech prosody: pitch $F_0$ contours, intensity dynamics, speaking rate, pauses, jitter, shimmer, spectral tilt, and MFCCs).

Its core architectural emphasis is **cross-modal sentiment–prosody mismatch**: identifying when a speaker's vocal delivery contradicts the literal polarity of their words (e.g., *"That's just great"* or *"Wonderful, another meeting"* spoken in a flat, tense, or fatigued tone), while avoiding false positives on congruent negative complaints (*"This traffic is completely unbearable today"*).

---

## Project Highlights

- **48-Dimensional Pure DSP Speech Prosody Extractor** (`sarcastone/prosody.py`) using NumPy & SciPy:
  - Pitch ($F_0$): Autocorrelation pitch tracker with parabolic interpolation, linear slope, terminal inflection delta, and local jitter.
  - Energy & Voice Quality: RMS dB dynamics, peak-to-mean ratio, shimmer, spectral centroid, 85% spectral rolloff, spectral tilt, and 13 MFCCs (mean & std).
  - Rhythm & Pauses: Syllable-nucleus peak speaking rate (`syl/s`), articulation rate, internal pause ratio, pause regions, and syllable duration variability.
- **Three-Model Comparative Framework** (`sarcastone/models.py`, `sarcastone/train.py`):
  1. **Text-Only Baseline**: Sublinear TF-IDF + literal valence & pragmatic cues + Logistic Regression.
  2. **Speech-Only Baseline**: 48-dim standardized prosody + PyTorch `SpeechProsodyMLP`.
  3. **SarcasTone Multimodal (`SarcasToneNet`)**: Dual-branch PyTorch Cross-Modal Mismatch Network with auxiliary valence supervision, explicit contradiction layer $\mathrm{ReLU}(\hat{v}_T \cdot (-\hat{v}_A))$, and gated modality attention.
- **Zero-Leakage Evaluation**: 5-Fold `StratifiedGroupKFold` grouped by utterance sentence across 240 utterances in 4 pragmatic quadrants.
- **Editorial Acoustic Studio UI** (`web/`): Calm, warm-alabaster web studio featuring synchronized waveform & $F_0$ pitch contour canvas, live microphone PCM WAV recording, `.wav` upload, interactive transcript override, modality benchmark charts, and deliverable exports.
- **Academic Deliverables** (`deliverables/`):
  - IEEE Two-Column Research Paper (`SarcasTone_IEEE_Paper.pdf` & `SarcasTone_IEEE_Paper.docx`)
  - Presentation Deck (`SarcasTone_Presentation.pptx` & `SarcasTone_Slides.html`)

---

## 5-Fold Cross-Validation Results

| Model Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Text-Only Baseline | 75.0% | 74.2% | 76.7% | 75.4% | 0.857 |
| Speech-Only Prosody MLP | 84.2% | 83.6% | 85.0% | 84.3% | 0.932 |
| **SarcasTone Multimodal** | **97.9%** | **99.2%** | **96.7%** | **97.9%** | **0.999** |

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate corpus, train models, and run 5-fold CV
python -m sarcastone.train

# 3. Generate IEEE paper (PDF/DOCX) and presentation slides (PPTX/HTML)
python -m scripts.generate_deliverables

# 4. Launch SarcasTone Studio
uvicorn sarcastone.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Project Metadata

- **Instructor:** Dr. Saurabh Kumar Srivastava (Office: M-245)
- **Email:** `saurabh.srivastava@bennett.edu.in`
