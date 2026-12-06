"""Stage 2 paths and read-only access to fitted Phase 1 artifacts."""

from hashlib import file_digest

import joblib
import numpy as np

from preprocessing.nsl_kdd import CONFIG_DIR, FAMILY_CODES, FEATURES, OUTPUT_DIR, ROOT, read_json

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "ann_multiclass.pth"
METADATA_PATH = MODELS_DIR / "ann_multiclass_metadata.json"
VALIDATION_PATH = MODELS_DIR / "ann_multiclass_validation.json"
ANN_TRAIN_PATH = OUTPUT_DIR / "ann_train.npz"
PREPROCESSOR_PATH = OUTPUT_DIR / "preprocessor.joblib"
FEATURE_NAMES_PATH = CONFIG_DIR / "feature_names.json"
PHASE1_PATHS = (
    PREPROCESSOR_PATH, FEATURE_NAMES_PATH, CONFIG_DIR / "schema.json", CONFIG_DIR / "label_mappings.json"
)
CLASS_NAMES = sorted(FAMILY_CODES, key=FAMILY_CODES.__getitem__)
CLASS_CODES = [FAMILY_CODES[name] for name in CLASS_NAMES]


def identity(path):
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest}


def phase1_identities():
    return [identity(path) for path in PHASE1_PATHS]


def load_preprocessor():
    processor = joblib.load(PREPROCESSOR_PATH)
    names = read_json(FEATURE_NAMES_PATH)
    if processor.feature_names_in_.tolist() != FEATURES or processor.get_feature_names_out().tolist() != names:
        raise ValueError("Phase 1 feature names do not match its fitted preprocessor.")
    return processor, names


def class_counts(labels):
    return {name: int(np.count_nonzero(labels == FAMILY_CODES[name])) for name in CLASS_NAMES}
