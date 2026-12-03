"""Project paths and acoustic/model configuration for SarcasTone."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
SAMPLES_DIR = DATA_DIR / "samples"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
DELIVERABLES_DIR = BASE_DIR / "deliverables"
WEB_DIR = BASE_DIR / "web"
STATIC_DIR = WEB_DIR / "static"

SAMPLE_RATE = 16000
FRAME_LENGTH_MS = 25.0
HOP_LENGTH_MS = 10.0
MIN_F0_HZ = 75.0
MAX_F0_HZ = 420.0
N_MFCC = 13
RANDOM_SEED = 42

for _dir in (DATA_DIR, CORPUS_DIR, SAMPLES_DIR, ARTIFACTS_DIR, MODELS_DIR, DELIVERABLES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
