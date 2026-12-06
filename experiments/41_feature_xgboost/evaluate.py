"""Compare the four cascades on the shared holdout, reusing archived baseline predictions."""

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from preprocessing.nsl_kdd import BINARY_CODES, FEATURES, LABELS, OUTPUT_DIR, ROOT, SCHEMA, read_json, write_json
from two_stage.predict import TwoStageIDS
from xgboost_comparison.artifacts import BASELINE_DIR, CLASSES, FAMILIES, RESULTS_DIR as XGB122_RESULTS, environment, load_split
from xgboost_comparison.evaluate import TIMED_RUNS, score, time_inference
from xgboost_comparison.predict import Predictions, XGBoostCascade
from .common import (
    METADATA_FILE, MODELS, ORDINAL_DATA, ORDINAL_EXPERIMENT, ORDINAL_METADATA, ORDINAL_VALIDATION,
    RESULTS, XGB122_METADATA, identity, ordinal_preprocessing, reference_configuration, verify_identity,
)
from .predict import XGBoost41
from .report import VARIANTS, write_comparison

SVM41_RESULTS = ORDINAL_EXPERIMENT / "results"


def load_holdout(preprocessing, archived_svm122, archived_svm41, archived_xgb122):
    spec = SCHEMA["splits"]["test"]
    source = ROOT / spec["file"]
    raw = preprocessing["raw_sources"]["test"]
    verify_identity(source, raw)
    if raw != archived_svm122["artifacts"]["raw_test"] or raw != archived_xgb122["artifacts"]["raw_test"]:
        raise ValueError("The frozen runs reference different original test files.")
    verify_identity(ORDINAL_METADATA, archived_svm41["artifacts"]["preprocessing_metadata"])
    verify_identity(ORDINAL_VALIDATION, archived_svm41["artifacts"]["preprocessing_validation"])
    path41, path122 = ORDINAL_DATA / "test.npz", OUTPUT_DIR / "test.npz"
    verify_identity(path41, preprocessing["artifacts"]["test"])
    verify_identity(path122, archived_svm122["artifacts"]["encoded_test"])
    verify_identity(path122, archived_xgb122["artifacts"]["encoded_test"])
    X41, binary, family, original = load_split(path41, spec["rows"], len(FEATURES), include_attack_label=True)
    X122, reference_binary, reference_family, reference_original = load_split(path122, spec["rows"], 122, include_attack_label=True)
    for values, expected in ((binary, reference_binary), (family, reference_family), (original, reference_original)):
        np.testing.assert_array_equal(values, expected, strict=True)
    if not np.isfinite(X41).all() or not np.isfinite(X122).all() or archived_svm122["label_mapping"] != LABELS:
        raise ValueError("Holdout inputs must be finite and use the shared label mapping.")
    attack = binary == BINARY_CODES["Attack"]
    actual = np.full(spec["rows"], "Normal", dtype=object)
    actual[attack] = np.asarray(FAMILIES)[family[attack]]
    rows = pd.DataFrame({
        "row_number": np.arange(1, spec["rows"] + 1), "original_attack_label": original,
        "actual_class": actual, "actual_binary": binary,
    })
    inputs = {41: pd.DataFrame(X41, columns=FEATURES, copy=False),
              122: pd.DataFrame(X122, columns=archived_svm122["feature_mapping"]["encoded_column_order"], copy=False)}
    return inputs, rows


def read_frozen_predictions(path, rows):
    archive = pd.read_csv(path)
    for key in ("row_number", "original_attack_label", "actual_class"):
        np.testing.assert_array_equal(archive[key].to_numpy(), rows[key].to_numpy())
    if "actual_binary" in archive:
        np.testing.assert_array_equal(archive["actual_binary"].to_numpy(), rows["actual_binary"].to_numpy())
    return archive


def get_predictions(frame, gate, final):
    return Predictions(frame[gate].to_numpy(), frame[final].to_numpy())


def assert_same_predictions(scored, archived):
    np.testing.assert_array_equal(scored.stage1_codes, archived.stage1_codes)
    np.testing.assert_array_equal(scored.labels, archived.labels)


def verify_scores(scored, cascade, gate):
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        np.testing.assert_allclose(scored[key], cascade[key], rtol=1e-12, atol=0)
    for clas in CLASSES:
        for key in ("precision", "recall", "f1", "support"):
            np.testing.assert_allclose(scored["per_class"][clas][key], cascade["per_class"][clas][key], rtol=1e-12, atol=0)
    current_gate = scored["binary_gate"]
    if (
        scored["records"] != cascade["records"] or scored["confusion_matrix"] != cascade["confusion_matrix"]
        or current_gate["confusion_matrix"] != gate["confusion_matrix"]
    ):
        raise ValueError("Frozen row-level predictions and aggregated scores disagree.")
    attack_recall = gate.get("attack_recall", gate.get("attack_detection_rate"))
    for key, expected in (("attack_recall", attack_recall), ("false_positive_rate", gate["false_positive_rate"]),
                          ("false_negative_rate", gate["false_negative_rate"])):
        np.testing.assert_allclose(current_gate[key], expected, rtol=1e-12, atol=0)


def main():
    preprocessing = ordinal_preprocessing()
    _, configuration = reference_configuration()
    svm122 = read_json(BASELINE_DIR / "metrics.json")
    svm41 = read_json(SVM41_RESULTS / "metrics.json")
    xgb122 = read_json(XGB122_RESULTS / "metrics.json")
    xgb41_model = XGBoost41()
    if xgb41_model.metadata["configuration"] != configuration:
        raise ValueError("The saved 41-column XGBoost configuration differs from the trained reference.")
    verify_identity(XGB122_METADATA, xgb41_model.metadata["reference_training_metadata"])
    verify_identity(XGB122_METADATA, xgb122["artifacts"]["xgboost_training_metadata"])
    matrices, rows = load_holdout(preprocessing, svm122, svm41, xgb122)

    svm122_path, svm41_path = BASELINE_DIR / "predictions.csv", SVM41_RESULTS / "paired_predictions.csv"
    xgb122_path = XGB122_RESULTS / "paired_predictions.csv"
    for directory in (svm41, xgb122):
        verify_identity(svm122_path, directory["artifacts"]["baseline_predictions"])
        verify_identity(BASELINE_DIR / "metrics.json", directory["artifacts"]["baseline_metrics"])
    old_svm122 = read_frozen_predictions(svm122_path, rows)
    old_svm41 = read_frozen_predictions(svm41_path, rows)
    old_xgb122 = read_frozen_predictions(xgb122_path, rows)
    frozen = {
        "svm_ann_122": get_predictions(old_svm122, "svm_prediction", "final_prediction"),
        "svm_ann_41": get_predictions(old_svm41, "svm_prediction_41", "final_prediction_41"),
        "xgb_xgb_122": get_predictions(old_xgb122, "xgboost_binary_prediction", "xgboost_final_prediction"),
    }
    assert_same_predictions(frozen["svm_ann_122"], get_predictions(old_svm41, "svm_prediction_122", "final_prediction_122"))
    assert_same_predictions(frozen["svm_ann_122"], get_predictions(old_xgb122, "svm_binary_prediction", "svm_ann_prediction"))

    svm122_model = TwoStageIDS()
    svm41_model = import_module("experiments.41_feature_replication.predict").SVMANN41()
    xgb122_model = XGBoostCascade()
    threads = svm122_model.ann.metadata["configuration"]["training"]["cpu_threads"]
    if threads != svm41_model.ann_metadata["configuration"]["training"]["cpu_threads"]:
        raise ValueError("Saved SVM–ANN runs specify different numbers of PyTorch threads.")
    torch.set_num_threads(threads)
    models = (svm122_model, svm41_model, xgb122_model, xgb41_model)
    fit_times = {
        "svm_ann_122": (svm122_model.svm.metadata["fit_seconds"], svm122_model.ann.metadata["fit_seconds"]),
        "svm_ann_41": (svm41_model.svm_metadata["fit_seconds"], svm41_model.ann_metadata["fit_seconds"]),
        **{key: tuple(model.metadata["stages"][stage]["fit_seconds"] for stage in ("binary", "multiclass"))
           for key, model in (("xgb_xgb_122", xgb122_model), ("xgb_xgb_41", xgb41_model))},
    }
    archived_scores = {
        "svm_ann_122": (svm122["complete_two_stage"], svm122["stage1_binary"]),
        "svm_ann_41": (svm41["ordinal_41"]["complete_two_stage"], svm41["ordinal_41"]["stage1_binary"]),
        "xgb_xgb_122": (xgb122["xgboost"], xgb122["xgboost"]["binary_gate"]),
    }
    actual, binary = rows["actual_class"].to_numpy(), rows["actual_binary"].to_numpy()
    metrics = {}
    for (key, (label, feature_count)), model in zip(VARIANTS.items(), models, strict=True):
        print(f"Benchmarking {label} on {len(rows):,} encoded rows.", flush=True)
        result, inference = time_inference(model.predict_encoded, matrices[feature_count])
        print(f"{label} median inference {inference['batch_seconds']:.4f} s.", flush=True)
        if key in frozen:
            assert_same_predictions(result, frozen[key])
            result = frozen[key]
        scored = score(actual, binary, result.labels, result.stage1_codes)
        if key in archived_scores:
            verify_scores(scored, *archived_scores[key])
        stage1, stage2 = fit_times[key]
        scored["timing"] = {"stage1_fit_seconds": stage1, "stage2_fit_seconds": stage2,
                            "total_fit_seconds": stage1 + stage2, "inference": inference}
        metrics[key] = scored
        rows[f"{key}_binary"] = result.stage1_codes
        rows[f"{key}_final"] = result.labels

    report = {
        "holdout_records": len(rows),
        "variants": metrics,
        "timing_protocol": {"warmup_passes": 1, "timed_passes": TIMED_RUNS, "inference_statistic": "median",
                            "scope": "Whole encoded holdout including both stages and routing after model load",
                            "torch_threads": threads},
        "validation": {"baseline_models_reproduce_all_archived_gate_and_final_predictions": True,
                       "baseline_rows_and_aggregated_scores_verified": True, "shared_held_out_target_order": True,
                       "new_models_reloaded_for_inference": True},
        "artifacts": {
            "raw_test": preprocessing["raw_sources"]["test"],
            "test_41": preprocessing["artifacts"]["test"], "test_122": svm122["artifacts"]["encoded_test"],
            "svm_ann_122": {"metrics": identity(BASELINE_DIR / "metrics.json"), "predictions": identity(svm122_path)},
            "svm_ann_41": {"metrics": identity(SVM41_RESULTS / "metrics.json"), "predictions": identity(svm41_path)},
            "xgb_xgb_122": {"metrics": identity(XGB122_RESULTS / "metrics.json"), "predictions": identity(xgb122_path)},
            "xgb_xgb_41": {"training": identity(MODELS / METADATA_FILE),
                           "models": {key: stage["model"] for key, stage in xgb41_model.metadata["stages"].items()}},
        },
        "environment": environment() | {"torch": str(torch.__version__)},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as temporary:
        staging = Path(temporary)
        rows.to_csv(staging / "paired_predictions.csv", index=False)
        write_comparison(staging, report)
        write_json(staging / "metrics.json", report)
        for path in staging.iterdir():
            path.replace(RESULTS / path.name)
    print(f"Saved the four-variant comparison to {RESULTS}.", flush=True)


if __name__ == "__main__":
    main()
