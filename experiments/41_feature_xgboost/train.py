"""Train and save the 41-input XGBoost gate and family classifier on the frozen training arrays."""

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xgboost as xgb

from preprocessing.nsl_kdd import BINARY_CODES, FEATURES, LABELS, ROOT, write_json
from xgboost_comparison.artifacts import environment, load_split
from xgboost_comparison.train import fit
from .common import (
    METADATA_FILE, MODEL_FILES, MODELS, ORDINAL_DATA, ORDINAL_METADATA, ORDINAL_VALIDATION, XGB122_METADATA,
    identity, ordinal_preprocessing, reference_configuration, verify_identity,
)


def load_training(config, preprocessing, reference):
    full_path, attack_path = ORDINAL_DATA / "train.npz", ORDINAL_DATA / "ann_train.npz"
    verify_identity(full_path, preprocessing["artifacts"]["train"])
    verify_identity(attack_path, preprocessing["artifacts"]["ann_train"])
    X, binary, family, _ = load_split(full_path, config["training_records"], config["feature_count"])
    attack_indices = np.flatnonzero(binary == BINARY_CODES["Attack"])
    if len(attack_indices) != config["attack_training_records"]:
        raise ValueError("Expected the original 58,630 training attacks.")
    with np.load(attack_path, allow_pickle=False) as archive:
        attack_X, attack_family = archive["X"], archive["y_family"]
        np.testing.assert_array_equal(archive["train_row_indices"], attack_indices, strict=True)
    np.testing.assert_array_equal(attack_X, X[attack_indices], strict=True)
    np.testing.assert_array_equal(attack_family, family[attack_indices], strict=True)
    if not np.isfinite(X).all():
        raise ValueError("Training features must be finite.")
    for stage, arrays, keys in (
        ("binary", (binary, family), ("y_binary", "y_family")),
        ("multiclass", (attack_indices, attack_family), ("train_row_indices", "y_family")),
    ):
        source = reference["training_sources"][stage]
        baseline_path = ROOT / source["path"]
        verify_identity(baseline_path, source)
        with np.load(baseline_path, allow_pickle=False) as baseline:
            for values, key in zip(arrays, keys, strict=True):
                np.testing.assert_array_equal(values, baseline[key], strict=True)
    return {"binary": (X, binary), "multiclass": (attack_X, attack_family)}


def verify_fitted_configuration(stage, reference, fitted):
    original = reference["stages"][stage]
    expected = deepcopy(original["resolved_xgboost_configuration"])
    expected["learner"]["learner_model_param"]["num_feature"] = str(len(FEATURES))
    resolved = deepcopy(fitted["resolved_xgboost_configuration"])
    # Exclude fitted state. The seed, seed_per_iteration and boost_from_average flags still have to match.
    for config in (resolved, expected):
        config["learner"]["generic_param"].pop("rng_state", None)
        config["learner"]["learner_model_param"].pop("base_score", None)
    if (
        fitted["applied_parameters"] != original["applied_parameters"] or resolved != expected
        or fitted["class_counts"] != original["class_counts"] or fitted["records"] != original["records"]
        or fitted["boosting_rounds"] != original["boosting_rounds"]
    ):
        raise ValueError(f"Fitted {stage} settings, class counts or rounds differ from the reference.")


def main():
    reference, configuration = reference_configuration()
    runtime = environment()
    if xgb.__version__ != reference["environment"]["packages"]["xgboost-cpu"] or runtime["packages"]["xgboost-cpu"] != xgb.__version__:
        raise ValueError("Use the same xgboost-cpu version as the frozen 122-feature fit.")
    data_metadata = ordinal_preprocessing()
    arrays = load_training(configuration, data_metadata, reference)
    metadata = {
        "experiment": "41-feature ordinal NSL-KDD XGBoost–XGBoost cascade",
        "configuration": configuration,
        "reference_training_metadata": identity(XGB122_METADATA),
        "feature_names": FEATURES,
        "label_mappings": LABELS,
        "preprocessing_metadata": identity(ORDINAL_METADATA),
        "preprocessing_validation": identity(ORDINAL_VALIDATION),
        "preprocessor": data_metadata["artifacts"]["preprocessor"],
        "training_sources": {"binary": data_metadata["artifacts"]["train"], "multiclass": data_metadata["artifacts"]["ann_train"]},
        "training_protocol": reference["training_protocol"],
        "environment": runtime,
        "xgboost_build": xgb.build_info(),
        "stages": {},
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as temporary:
        output = Path(temporary)
        for stage, filename in MODEL_FILES.items():
            X, labels = arrays[stage]
            info = fit(stage, X, labels, FEATURES, configuration, output / filename)
            # The shared 122-feature fit helper writes to the supplied staging path and returns a 122-experiment path.
            info["model"]["path"] = (MODELS / filename).relative_to(ROOT).as_posix()
            verify_fitted_configuration(stage, reference, info)
            metadata["stages"][stage] = info
        metadata["resolved_configuration_verification"] = {
            "verified": True, "excluded_fitted_state": ["rng_state", "base_score"], "updated_feature_count": len(FEATURES),
        }
        metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["total_fit_seconds"] = sum(stage["fit_seconds"] for stage in metadata["stages"].values())
        write_json(output / METADATA_FILE, metadata)
        for filename in (*MODEL_FILES.values(), METADATA_FILE):
            (output / filename).replace(MODELS / filename)
    print(f"Saved and verified both 41-input models. Fit time {metadata['total_fit_seconds']:.3f} s.", flush=True)


if __name__ == "__main__":
    main()
