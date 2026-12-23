import os
from pathlib import Path

SEED = int(os.getenv("SEED", "42"))


def model_dir() -> Path:
    return Path(os.getenv("MODEL_DIR", "artifacts"))


def model_path() -> Path:
    return model_dir() / "model.joblib"


def metrics_path() -> Path:
    return model_dir() / "metrics.json"
