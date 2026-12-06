"""Score the frozen XGBoost cascade and compare it with archived SVM–ANN predictions."""

import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from preprocessing.nsl_kdd import BINARY_CODES, LABELS, ROOT, SCHEMA, encode_targets, read_json, write_json
from .artifacts import (
    ANN_METADATA_PATH, BASELINE_DIR, CLASSES, FAMILIES, METADATA_FILE, MODELS_DIR, RESULTS_DIR, SVM_METADATA_PATH,
    TEST_PATH, environment, identity, load_split,
)
from .predict import XGBoostCascade
from .report import write_report

TIMED_RUNS = 3


def score(actual, binary, labels, gate):
    if not np.isin(labels, CLASSES).all() or not np.isin(gate, list(BINARY_CODES.values())).all():
        raise ValueError("Unexpected prediction labels or gate codes.")
    forwarded = gate == BINARY_CODES["Attack"]
    np.testing.assert_array_equal(labels != "Normal", forwarded)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, labels, labels=CLASSES, zero_division=0
    )
    matrix = confusion_matrix(actual, labels, labels=CLASSES)
    tn, fp, fn, tp = confusion_matrix(binary, gate, labels=list(BINARY_CODES.values())).ravel().tolist()
    return {
        "records": len(actual),
        "accuracy": float(np.mean(actual == labels)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(CLASSES)
        },
        "confusion_matrix": {"class_order": list(CLASSES), "counts": matrix.tolist()},
        "prediction_counts": dict(zip(CLASSES, matrix.sum(axis=0).tolist())),
        "binary_gate": {
            "attack_recall": tp / (tp + fn),
            "false_positive_rate": fp / (fp + tn),
            "false_negative_rate": fn / (tp + fn),
            "forwarded_records": int(forwarded.sum()),
            "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        },
    }


def verify_baseline(archive, row_metrics, received_counts):
    metrics = archive["complete_two_stage"]
    for name in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        np.testing.assert_allclose(row_metrics[name], metrics[name], rtol=1e-12, atol=0)
    for name in CLASSES:
        for metric in ("precision", "recall", "f1", "support"):
            np.testing.assert_allclose(
                row_metrics["per_class"][name][metric], metrics["per_class"][name][metric], rtol=1e-12, atol=0
            )
    if not (
        metrics["records"] == archive["routing"]["total_input_records"] == row_metrics["records"]
        and metrics["confusion_matrix"] == row_metrics["confusion_matrix"]
        and row_metrics["prediction_counts"] == archive["routing"]["final_prediction_counts"]
    ):
        raise ValueError("Aggregated archived SVM–ANN metrics disagree with the archived prediction rows.")
    np.testing.assert_array_equal(received_counts, row_metrics["confusion_matrix"]["counts"])
    gate = row_metrics["binary_gate"]
    archived_gate = archive["stage1_binary"]
    if gate["confusion_matrix"] != archived_gate["confusion_matrix"] or (
        gate["forwarded_records"] != archive["routing"]["forwarded_to_ann"]
    ):
        raise ValueError("Archived SVM gate counts disagree with the archived prediction rows.")
    for key, archived_key in (
        ("attack_recall", "attack_detection_rate"),
        ("false_positive_rate", "false_positive_rate"),
        ("false_negative_rate", "false_negative_rate"),
    ):
        np.testing.assert_allclose(gate[key], archived_gate[archived_key], rtol=1e-12, atol=0)
        gate[key] = archived_gate[archived_key]
    return row_metrics | {key: metrics[key] for key in row_metrics if key in metrics}


def time_inference(predict, encoded):
    reference = predict(encoded)
    samples = []
    for _ in range(TIMED_RUNS):
        started = perf_counter()
        result = predict(encoded)
        samples.append(perf_counter() - started)
        np.testing.assert_array_equal(result.stage1_codes, reference.stage1_codes)
        np.testing.assert_array_equal(result.labels, reference.labels)
    seconds = median(samples)
    return reference, {"batch_seconds": seconds, "runs_seconds": samples, "records_per_second": len(encoded) / seconds}


def benchmark_baseline(encoded, gate, labels):
    """Time the original inference entry point in memory and require archived prediction equality."""
    import torch
    from two_stage.predict import TwoStageIDS

    baseline = TwoStageIDS()
    torch.set_num_threads(baseline.ann.metadata["configuration"]["training"]["cpu_threads"])
    result, timing = time_inference(baseline.predict_encoded, encoded)
    np.testing.assert_array_equal(result.stage1_codes, gate)
    np.testing.assert_array_equal(result.labels, labels)
    return timing


def paired_comparison(actual, baseline, candidate, baseline_gate, candidate_gate):
    sv_correct = actual == baseline
    xg_correct = actual == candidate
    return {
        "same_final_label": int(np.count_nonzero(baseline == candidate)),
        "different_final_label": int(np.count_nonzero(baseline != candidate)),
        "different_binary_decision": int(np.count_nonzero(baseline_gate != candidate_gate)),
        "both_correct": int(np.count_nonzero(sv_correct & xg_correct)),
        "only_svm_ann_correct": int(np.count_nonzero(sv_correct & ~xg_correct)),
        "only_xgboost_correct": int(np.count_nonzero(xg_correct & ~sv_correct)),
        "both_incorrect": int(np.count_nonzero(~sv_correct & ~xg_correct)),
        "predicted_label_crosstab": {
            "class_order": list(CLASSES),
            "rows": "SVM–ANN prediction",
            "columns": "XGBoost–XGBoost prediction",
            "counts": confusion_matrix(baseline, candidate, labels=CLASSES).tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-baseline", action="store_true",
        help="Also time the frozen SVM–ANN models in memory and verify equality with the archived outputs.",
    )
    args = parser.parse_args()
    cascade = XGBoostCascade()
    training = cascade.metadata
    config = training["configuration"]
    archive_path = BASELINE_DIR / "metrics.json"
    predictions_path = BASELINE_DIR / "predictions.csv"
    matrix_path = BASELINE_DIR / "confusion_matrix.csv"
    archive = read_json(archive_path)
    raw_test = identity(ROOT / SCHEMA["splits"]["test"]["file"])
    encoded_test = identity(TEST_PATH)
    provenance = archive["artifacts"]
    if not (
        provenance["raw_test"] == raw_test
        and provenance["encoded_test"] == encoded_test
        and provenance["phase1"] == training["phase1"]
        and provenance["svm_training_data"] == training["training_sources"]["binary"]
        and provenance["ann_training_data"] == training["training_sources"]["multiclass"]
        and archive["feature_mapping"]["encoded_column_order"] == cascade.feature_names
        and archive["label_mapping"] == LABELS
        and provenance["svm_metadata"] == identity(SVM_METADATA_PATH)
        and provenance["ann_metadata"] == identity(ANN_METADATA_PATH)
    ):
        raise ValueError("Baseline and XGBoost data or label provenance differ.")

    records = config["test_records"]
    X, binary, family, original_labels = load_split(TEST_PATH, records, len(cascade.feature_names), True)
    encoded = pd.DataFrame(X, columns=cascade.feature_names, copy=False)
    print(f"Scoring {records:,} holdout rows with the reloaded XGBoost models.", flush=True)
    result, xgb_timing = time_inference(cascade.predict_encoded, encoded)
    check_binary, check_family = encode_targets(pd.DataFrame({"attack_label": original_labels}))
    np.testing.assert_array_equal(binary, check_binary)
    np.testing.assert_array_equal(family, check_family)
    actual = np.full(records, "Normal", dtype=object)
    attack_rows = binary == BINARY_CODES["Attack"]
    actual[attack_rows] = np.asarray(FAMILIES)[family[attack_rows]]

    baseline = pd.read_csv(predictions_path)
    row_numbers = np.arange(1, records + 1)
    np.testing.assert_array_equal(baseline["row_number"].to_numpy(), row_numbers)
    np.testing.assert_array_equal(baseline["original_attack_label"].to_numpy(), original_labels)
    np.testing.assert_array_equal(baseline["actual_class"].to_numpy(), actual)
    baseline_gate = baseline["svm_prediction"].to_numpy()
    baseline_labels = baseline["final_prediction"].to_numpy()
    np.testing.assert_array_equal(baseline["forwarded_to_ann"].to_numpy(), baseline_gate == BINARY_CODES["Attack"])
    baseline_metrics = score(actual, binary, baseline_labels, baseline_gate)
    archived_matrix = pd.read_csv(matrix_path, index_col="actual").loc[list(CLASSES), list(CLASSES)]
    baseline_metrics = verify_baseline(archive, baseline_metrics, archived_matrix.to_numpy())
    xgb_metrics = score(actual, binary, result.labels, result.stage1_codes)
    paired = paired_comparison(actual, baseline_labels, result.labels, baseline_gate, result.stage1_codes)
    baseline_timing = None
    if args.benchmark_baseline:
        print("Timing the frozen SVM–ANN cascade and checking its predictions against the archive.", flush=True)
        baseline_timing = benchmark_baseline(encoded, baseline_gate, baseline_labels)
    svm_fit = read_json(SVM_METADATA_PATH)["fit_seconds"]
    ann_fit = read_json(ANN_METADATA_PATH)["fit_seconds"]

    report = {
        "holdout_records": records,
        "baseline": baseline_metrics,
        "xgboost": xgb_metrics,
        "paired_comparison": paired,
        "timing": {
            "inference_scope": "Single encoded holdout batch including both stages and routing. Model loading, file I/O and preprocessing excluded.",
            "warmup_runs": 1,
            "timed_runs": TIMED_RUNS,
            "inference_statistic": "median wall-clock seconds",
            "baseline": {
                "stage1_fit_seconds": svm_fit,
                "stage2_fit_seconds": ann_fit,
                "total_fit_seconds": svm_fit + ann_fit,
                "fit_source": "Archived SVM and ANN training metadata",
                "inference": baseline_timing,
                "inference_matches_archive": True if args.benchmark_baseline else None,
            },
            "xgboost": {
                "stage1_fit_seconds": training["stages"]["binary"]["fit_seconds"],
                "stage2_fit_seconds": training["stages"]["multiclass"]["fit_seconds"],
                "total_fit_seconds": training["total_fit_seconds"],
                "inference": xgb_timing,
            },
        },
        "validation": {
            "baseline_rows_and_metrics_verified": True,
            "xgboost_reloaded_model_inference": True,
            "training_reload_checks": {stage: info["reload_verification"] for stage, info in training["stages"].items()},
        },
        "artifacts": {
            "raw_test": raw_test,
            "encoded_test": encoded_test,
            "baseline_metrics": identity(archive_path),
            "baseline_predictions": identity(predictions_path),
            "baseline_confusion_matrix": identity(matrix_path),
            "xgboost_training_metadata": identity(MODELS_DIR / METADATA_FILE),
            "xgboost_models": {stage: info["model"] for stage, info in training["stages"].items()},
        },
        "environment": environment(),
    }
    rows = pd.DataFrame({
        "row_number": row_numbers,
        "original_attack_label": original_labels,
        "actual_class": actual,
        "actual_binary": binary,
        "svm_binary_prediction": baseline_gate,
        "svm_ann_prediction": baseline_labels,
        "xgboost_binary_prediction": result.stage1_codes,
        "xgboost_final_prediction": result.labels,
    })
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULTS_DIR) as temporary:
        output = Path(temporary)
        rows.to_csv(output / "paired_predictions.csv", index=False)
        write_json(output / "metrics.json", report)
        write_report(output, report, training)
        for file in output.iterdir():
            file.replace(RESULTS_DIR / file.name)
    print(f"Compared {records:,} aligned rows. SVM–ANN accuracy {baseline_metrics['accuracy']:.2%}. "
          f"XGBoost–XGBoost accuracy {xgb_metrics['accuracy']:.2%}. Report saved to {RESULTS_DIR}.")


if __name__ == "__main__":
    main()
