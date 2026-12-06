"""Shared paths and integrity checks for the isolated 41-column experiment."""

from importlib.metadata import version
from pathlib import Path
import platform

import numpy as np

from preprocessing.nsl_kdd import BINARY_CODES, FAMILY_CODES, FEATURES, LABELS, ROOT, SCHEMA, read_json
from stage2.artifacts import identity

EXPERIMENT = Path(__file__).resolve().parent
DATA = EXPERIMENT / "data"
MODELS = EXPERIMENT / "models"
RESULTS = EXPERIMENT / "results"
PREPROCESSOR = DATA / "preprocessor_41.joblib"
PREPROCESSING_METADATA = DATA / "preprocessing_metadata.json"
SVM_MODEL = MODELS / "svm_binary_41.joblib"
ANN_MODEL = MODELS / "ann_multiclass_41.pth"
SVM_METADATA = MODELS / "svm_binary_41_metadata.json"
ANN_METADATA = MODELS / "ann_multiclass_41_metadata.json"
BASELINE = ROOT / "results" / "two_stage"
BASELINE_SVM = ROOT / "models" / "svm_binary_metadata.json"
BASELINE_ANN = ROOT / "models" / "ann_multiclass_metadata.json"
FAMILIES = tuple(sorted(FAMILY_CODES, key=FAMILY_CODES.__getitem__))
FINAL_CLASSES = ("Normal", *FAMILIES)
ATTACK_TRAIN_RECORDS = 58630
RAW_SHA256 = {
    "train": "0b732256db3e34094774988f8f902966db7fde73d4984c002d6726d201f2523c",
    "test": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
}


def raw_identities():
    artifacts = {split: identity(ROOT / spec["file"]) for split, spec in SCHEMA["splits"].items()}
    if {name: info["sha256"] for name, info in artifacts.items()} != RAW_SHA256:
        raise ValueError("The original NSL-KDD source files do not match the frozen SHA-256 fingerprints.")
    return artifacts


def verify_identity(path, recorded):
    current = identity(path)
    if current != recorded:
        raise ValueError(f"Artifact differs from its recorded SHA-256 identity: {path}")
    return current


def preprocessing_metadata():
    metadata = read_json(PREPROCESSING_METADATA)
    if metadata["feature_names"] != FEATURES or len(FEATURES) != 41 or metadata["label_mappings"] != LABELS:
        raise ValueError("The experiment schema or target codes differ from Phase 1.")
    return metadata


def read_array(split, metadata):
    path = DATA / f"{split}.npz"
    verify_identity(path, metadata["artifacts"][split])
    with np.load(path, allow_pickle=False) as source:
        arrays = dict(source)
    length = ATTACK_TRAIN_RECORDS if split == "ann_train" else SCHEMA["splits"][split]["rows"]
    matrix = arrays["X"]
    if matrix.shape != (length, len(FEATURES)) or matrix.dtype != np.float64 or not np.isfinite(matrix).all():
        raise ValueError(f"Expected {length:,} rows of finite float64 values in 41 columns in {path}.")
    return arrays


def class_counts(values, mapping):
    return {name: int(np.count_nonzero(values == code)) for name, code in mapping.items()}


def verify_split_labels(arrays):
    length = len(arrays["X"])
    binary, family = arrays["y_binary"], arrays["y_family"]
    if binary.shape != (length,) or family.shape != (length,):
        raise ValueError("Invalid target array shape.")
    attacks = binary == BINARY_CODES["Attack"]
    if (
        not np.isin(binary, list(BINARY_CODES.values())).all()
        or not np.isin(family[attacks], list(FAMILY_CODES.values())).all()
        or np.any(family[~attacks] != LABELS["normal_family_code"])
    ):
        raise ValueError("Invalid or inconsistent binary and family target codes.")


def environment(*packages):
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": {name: version(name) for name in packages},
    }
