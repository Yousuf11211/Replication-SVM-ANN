"""Read-only access to Phase 1 and integrity helpers for Stage 1 artifacts."""

from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from preprocessing.nsl_kdd import BINARY_CODES, CONFIG_DIR, FEATURES, OUTPUT_DIR, ROOT, read_json, write_json

STAGE_CONFIG = Path(__file__).with_name("config.json")
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "svm_binary.joblib"
METADATA_PATH = MODELS_DIR / "svm_binary_metadata.json"
VALIDATION_PATH = MODELS_DIR / "svm_binary_validation.json"
PREPROCESSOR_PATH = OUTPUT_DIR / "preprocessor.joblib"
FEATURE_NAMES_PATH = CONFIG_DIR / "feature_names.json"
PHASE1_FILES = (
    PREPROCESSOR_PATH, FEATURE_NAMES_PATH, CONFIG_DIR / "schema.json", CONFIG_DIR / "label_mappings.json"
)


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def identity(path):
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}


def phase1_identity():
    return [identity(path) for path in PHASE1_FILES]


def load_preprocessor():
    processor = joblib.load(PREPROCESSOR_PATH)
    names = read_json(FEATURE_NAMES_PATH)
    if processor.feature_names_in_.tolist() != FEATURES or processor.get_feature_names_out().tolist() != names:
        raise ValueError("Phase 1 feature names do not match the fitted preprocessor.")
    return processor, names


def load_encoded_split(path, shape, names):
    with np.load(path, allow_pickle=False) as saved:
        X, y = saved["X"], saved["y_binary"]
    if X.shape != tuple(shape) or y.shape != (shape[0],) or len(names) != shape[1]:
        raise ValueError(f"{path.name} has unexpected shapes X={X.shape}, y={y.shape}.")
    if not np.isfinite(X).all() or not np.array_equal(np.unique(y), sorted(BINARY_CODES.values())):
        raise ValueError(f"{path.name} must have finite features and both binary classes.")
    return pd.DataFrame(X, columns=names, copy=False), y


def class_counts(labels):
    return {name: int(np.count_nonzero(labels == code)) for name, code in BINARY_CODES.items()}


def write_json_atomic(path, value):
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        write_json(staged, value)
        staged.replace(path)
