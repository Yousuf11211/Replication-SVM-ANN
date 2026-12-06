"""Paths and read-only access to the replication's encoded data and provenance."""

import importlib.metadata
import os
import platform

import numpy as np

from preprocessing.nsl_kdd import BINARY_CODES, FAMILY_CODES, LABELS, OUTPUT_DIR, ROOT, read_json
from stage2.artifacts import ANN_TRAIN_PATH, FEATURE_NAMES_PATH, identity, phase1_identities

CONFIG_PATH = ROOT / "xgboost_comparison" / "config.json"
MODELS_DIR = ROOT / "models" / "xgboost_comparison"
RESULTS_DIR = ROOT / "results" / "xgboost_comparison"
BASELINE_DIR = ROOT / "results" / "two_stage"
SVM_METADATA_PATH = ROOT / "models" / "svm_binary_metadata.json"
ANN_METADATA_PATH = ROOT / "models" / "ann_multiclass_metadata.json"
TRAIN_PATH = OUTPUT_DIR / "train.npz"
TEST_PATH = OUTPUT_DIR / "test.npz"
MODEL_FILES = {"binary": "binary.ubj", "multiclass": "multiclass.ubj"}
METADATA_FILE = "training_metadata.json"
FAMILIES = tuple(sorted(FAMILY_CODES, key=FAMILY_CODES.__getitem__))
CLASSES = ("Normal", *FAMILIES)


def feature_names(feature_count):
    names = read_json(FEATURE_NAMES_PATH)
    if len(names) != feature_count or len(set(names)) != feature_count:
        raise ValueError(f"Expected {feature_count} unique ordered features in {FEATURE_NAMES_PATH}.")
    return names


def load_split(path, records, columns, include_attack_label=False):
    """Read the existing float64 matrix and supervised targets in saved row order."""
    with np.load(path, allow_pickle=False) as saved:
        X, binary, family = (saved[key] for key in ("X", "y_binary", "y_family"))
        attack_label = saved["attack_label"] if include_attack_label else None
    if X.shape != (records, columns) or X.dtype != np.float64:
        raise ValueError(f"Unexpected feature shape or dtype in {path}.")
    if binary.shape != (records,) or family.shape != (records,):
        raise ValueError(f"Unexpected target shape in {path}.")
    if not np.isin(binary, list(BINARY_CODES.values())).all():
        raise ValueError(f"Invalid binary target codes in {path}.")
    is_attack = binary == BINARY_CODES["Attack"]
    if not np.isin(family[is_attack], list(FAMILY_CODES.values())).all() or np.any(
        family[~is_attack] != LABELS["normal_family_code"]
    ):
        raise ValueError(f"Invalid or inconsistent family target codes in {path}.")
    if attack_label is not None and attack_label.shape != (records,):
        raise ValueError(f"Unexpected original attack label shape in {path}.")
    return X, binary, family, attack_label


def verify_training_inputs():
    """Verify that the training inputs match those used by the two frozen baseline models."""
    svm = read_json(SVM_METADATA_PATH)
    ann = read_json(ANN_METADATA_PATH)
    phase1 = phase1_identities()
    if phase1 != svm["preprocessing_artifacts"] or phase1 != ann["preprocessing_artifacts"]:
        raise ValueError("Phase 1 artifact hashes differ from the frozen SVM–ANN metadata.")
    inputs = {"binary": identity(TRAIN_PATH), "multiclass": identity(ANN_TRAIN_PATH)}
    if inputs != {"binary": svm["training_array"], "multiclass": ann["training_array"]}:
        raise ValueError("Encoded training array hashes differ from the frozen SVM–ANN metadata.")
    return phase1, inputs


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("xgboost-cpu", "numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib")
        },
    }
