"""Fit both XGBoost stages on the frozen NSL-KDD training archives only."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import xgboost as xgb

from preprocessing.nsl_kdd import BINARY_CODES, FAMILY_CODES, LABELS, ROOT, read_json, write_json
from .artifacts import (
    ANN_TRAIN_PATH, CONFIG_PATH, METADATA_FILE, MODEL_FILES, MODELS_DIR, TRAIN_PATH,
    environment, feature_names, identity, load_split, verify_training_inputs,
)
from .predict import load_booster, predict_scores


def load_training(config):
    columns = config["feature_count"]
    X, binary, family, _ = load_split(TRAIN_PATH, config["training_records"], columns)
    attack_indices = np.flatnonzero(binary == BINARY_CODES["Attack"])
    if attack_indices.size != config["attack_training_records"]:
        raise ValueError("Unexpected number of attacks in the frozen training partition.")
    with np.load(ANN_TRAIN_PATH, allow_pickle=False) as archive:
        attack_X = archive["X"]
        attack_family = archive["y_family"]
        np.testing.assert_array_equal(archive["train_row_indices"], attack_indices, strict=True)
    np.testing.assert_array_equal(attack_X, X[attack_indices], strict=True)
    np.testing.assert_array_equal(attack_family, family[attack_indices], strict=True)
    return {"binary": (X, binary), "multiclass": (attack_X, attack_family)}


def fit(stage, X, targets, names, config, path):
    spec = config[stage]
    mapping = BINARY_CODES if stage == "binary" else FAMILY_CODES
    counts = {name: int(np.count_nonzero(targets == code)) for name, code in mapping.items()}
    if not all(counts.values()):
        raise ValueError(f"The {stage} training array must contain all expected classes.")
    params = config["shared_parameters"] | spec["parameters"]
    matrix = xgb.DMatrix(X, label=targets, feature_names=names, nthread=params["nthread"])
    print(f"Fitting {stage} on {len(X):,} saved rows for {spec['rounds']} rounds.", flush=True)
    started = perf_counter()
    model = xgb.train(params, matrix, num_boost_round=spec["rounds"])
    elapsed = perf_counter() - started

    resolved = json.loads(model.save_config())
    model.save_model(path)
    restored = load_booster(path, names, config, stage)
    original_scores = predict_scores(model, X)
    if not np.isfinite(original_scores).all():
        raise RuntimeError(f"Non-finite {stage} scores during save/reload verification.")
    np.testing.assert_array_equal(predict_scores(restored, X), original_scores, strict=True)
    info = identity(path)
    info["path"] = (MODELS_DIR / path.name).relative_to(ROOT).as_posix()
    return {
        "model": info,
        "records": len(X),
        "class_counts": counts,
        "applied_parameters": params,
        "resolved_xgboost_configuration": resolved,
        "boosting_rounds": model.num_boosted_rounds(),
        "fit_seconds": elapsed,
        "reload_verification": {"exact_probability_match": True, "training_rows_scored": len(X)},
    }


def main():
    config = read_json(CONFIG_PATH)
    names = feature_names(config["feature_count"])
    phase1, source_arrays = verify_training_inputs()
    data = load_training(config)
    metadata = {
        "experiment": "Two-stage XGBoost on the frozen NSL-KDD replication inputs",
        "configuration_artifact": identity(CONFIG_PATH),
        "configuration": config,
        "feature_names": names,
        "label_mappings": LABELS,
        "phase1": phase1,
        "training_sources": source_arrays,
        "training_protocol": {
            "monitoring_partitions": [],
            "early_stopping": False,
            "class_or_sample_weights": None,
            "resampling": False,
            "initial_intercept": "XGBoost's training-label estimate under each objective",
            "missing_value": "NaN (XGBoost DMatrix default)",
            "timing_scope": "Wall-clock time in xgboost.train, excluding DMatrix construction and model I/O",
        },
        "environment": environment(),
        "xgboost_build": xgb.build_info(),
        "stages": {},
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODELS_DIR) as temporary:
        output = Path(temporary)
        for stage, filename in MODEL_FILES.items():
            X, targets = data[stage]
            metadata["stages"][stage] = fit(stage, X, targets, names, config, output / filename)
        metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["total_fit_seconds"] = sum(stage["fit_seconds"] for stage in metadata["stages"].values())
        write_json(output / METADATA_FILE, metadata)
        for filename in (*MODEL_FILES.values(), METADATA_FILE):
            (output / filename).replace(MODELS_DIR / filename)
    print(f"Both models saved and reloaded with identical scores. Fit time {metadata['total_fit_seconds']:.3f} s.")


if __name__ == "__main__":
    main()
