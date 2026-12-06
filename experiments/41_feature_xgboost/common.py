"""Read the frozen 41-column representation and the trained 122-column reference settings."""

from pathlib import Path

from preprocessing.nsl_kdd import FEATURES, LABELS, ROOT, read_json
from stage2.artifacts import identity
from xgboost_comparison.artifacts import METADATA_FILE, MODEL_FILES, MODELS_DIR as XGB122_MODELS

EXPERIMENT = Path(__file__).resolve().parent
MODELS = EXPERIMENT / "models"
RESULTS = EXPERIMENT / "results"
ORDINAL_EXPERIMENT = ROOT / "experiments" / "41_feature_replication"
ORDINAL_DATA = ORDINAL_EXPERIMENT / "data"
ORDINAL_METADATA = ORDINAL_DATA / "preprocessing_metadata.json"
ORDINAL_VALIDATION = ORDINAL_DATA / "validation.json"
XGB122_METADATA = XGB122_MODELS / METADATA_FILE


def verify_identity(path, reference):
    if identity(path) != reference:
        raise ValueError(f"The SHA-256 identity differs from the archived artifact: {path}.")


def ordinal_preprocessing():
    metadata = read_json(ORDINAL_METADATA)
    validation = read_json(ORDINAL_VALIDATION)
    if (
        metadata["feature_names"] != FEATURES or len(FEATURES) != 41 or metadata["label_mappings"] != LABELS
        or metadata["fit_partition"] != "train" or metadata["fit_records"] != 125973
        or metadata["raw_sources"] != validation["raw_sources"]
        or metadata["artifacts"] != validation["preprocessing_artifacts"]
        or not validation["fitted_parameters_verified_against_training_only"]
        or not validation["labels_and_row_order_match_frozen_122_column_archives"]
        or not validation["all_encoded_inputs_finite"]
        or not validation["attack_training_indices_verified"]
    ):
        raise ValueError("The saved 41-column preprocessing lacks the expected schema, labels, or validation.")
    verify_identity(ORDINAL_DATA / "preprocessor_41.joblib", metadata["artifacts"]["preprocessor"])
    return metadata


def reference_configuration():
    reference = read_json(XGB122_METADATA)
    config = reference["configuration"]
    parameters = config["shared_parameters"]
    if (
        config["feature_count"] != 122 or config["training_records"] != 125973
        or config["attack_training_records"] != 58630 or config["test_records"] != 22544
        or config["binary"]["rounds"] != 150 or config["multiclass"]["rounds"] != 200
        or config["binary_threshold"] != 0.5 or parameters["seed"] != 42
        or reference["label_mappings"] != LABELS or reference["training_protocol"]["resampling"]
        or reference["training_protocol"]["early_stopping"] or parameters["subsample"] != 1
        or reference["training_protocol"]["class_or_sample_weights"] is not None
        or reference["training_protocol"]["monitoring_partitions"]
    ):
        raise ValueError("The frozen XGBoost configuration differs from the requested experiment.")
    return reference, config | {"feature_count": len(FEATURES)}
