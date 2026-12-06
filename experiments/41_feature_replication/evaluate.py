"""Score the reloaded 41-column models and compare against the frozen 122-column replication."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from preprocessing.nsl_kdd import BINARY_CODES, FEATURES, LABELS, OUTPUT_DIR, ROOT, SCHEMA, read_json, read_split, write_json
from two_stage.evaluate import binary_metrics, classification_metrics
from two_stage.predict import Predictions, TwoStageIDS
from .common import (
    ANN_METADATA, BASELINE, BASELINE_ANN, BASELINE_SVM, DATA, FAMILIES, FINAL_CLASSES, PREPROCESSING_METADATA,
    RESULTS, SVM_METADATA, environment, identity, raw_identities, read_array, verify_identity, verify_split_labels,
)
from .predict import SVMANN41
from .report import write_comparison

TIMED_PASSES = 3


def assert_predictions(result, reference):
    np.testing.assert_array_equal(result.stage1_codes, reference.stage1_codes)
    np.testing.assert_array_equal(result.labels, reference.labels)


def benchmark(name, predict, X, expected=None):
    print(f"{name} inference on {len(X):,} encoded rows. Warming up.", flush=True)
    reference = predict(X)
    if expected is not None:
        assert_predictions(reference, expected)
    samples = []
    for iteration in range(1, TIMED_PASSES + 1):
        start = perf_counter()
        result = predict(X)
        seconds = perf_counter() - start
        assert_predictions(result, reference)
        samples.append(seconds)
        print(f"{name} timed pass {iteration}/{TIMED_PASSES} took {seconds:.3f} s.", flush=True)
    return reference, {"seconds": median(samples), "samples_seconds": samples}


def load_baseline(test, actual, raw):
    archived = read_json(BASELINE / "metrics.json")
    if archived["artifacts"]["raw_test"] != raw["test"] or archived["label_mapping"] != LABELS:
        raise ValueError("The 122-column archive uses different holdout inputs or label mappings.")
    verify_identity(BASELINE_SVM, archived["artifacts"]["svm_metadata"])
    verify_identity(BASELINE_ANN, archived["artifacts"]["ann_metadata"])
    test_path = OUTPUT_DIR / "test.npz"
    verify_identity(test_path, archived["artifacts"]["encoded_test"])
    names = archived["feature_mapping"]["encoded_column_order"]
    with np.load(test_path, allow_pickle=False) as source:
        for key in ("y_binary", "y_family", "attack_label", "difficulty"):
            np.testing.assert_array_equal(test[key], source[key], strict=True)
        X = pd.DataFrame(source["X"], columns=names, copy=False)
    if X.shape != (len(actual), 122):
        raise ValueError("The saved 122-column holdout has unexpected dimensions.")
    rows = pd.read_csv(BASELINE / "predictions.csv")
    np.testing.assert_array_equal(rows["row_number"].to_numpy(), np.arange(1, len(actual) + 1))
    np.testing.assert_array_equal(rows["original_attack_label"].to_numpy(), test["attack_label"])
    np.testing.assert_array_equal(rows["actual_class"].to_numpy(), actual)
    result = Predictions(rows["svm_prediction"].to_numpy(), rows["final_prediction"].to_numpy())
    np.testing.assert_array_equal(rows["forwarded_to_ann"].to_numpy(), result.stage1_codes == BINARY_CODES["Attack"])
    if binary_metrics(test["y_binary"], result.stage1_codes) != archived["stage1_binary"]:
        raise ValueError("Archived SVM predictions and metrics disagree.")
    scored = classification_metrics(actual, result.labels, list(FINAL_CLASSES))
    archived_cascade = archived["complete_two_stage"]
    if any(scored[name] != archived_cascade[name] for name in scored):
        raise ValueError("Archived cascade predictions and metrics disagree.")
    return archived, X, result


def check_config(candidate, baseline_svm, baseline_ann):
    expected = baseline_ann["configuration"]
    expected = expected | {"architecture": expected["architecture"] | {"input_features": len(FEATURES)}}
    if (
        candidate.ann_metadata["configuration"] != expected
        or candidate.ann_metadata["epochs_completed"] != expected["training"]["epochs"]
        or candidate.svm_metadata["resolved_svc_parameters"] != baseline_svm["resolved_svc_parameters"]
        or candidate.svm.get_params() != baseline_svm["resolved_svc_parameters"]
    ):
        raise ValueError("The comparison requires the original fitted model settings apart from the ANN input dimension.")
    verify_identity(BASELINE_SVM, candidate.svm_metadata["configuration_source"])
    verify_identity(BASELINE_ANN, candidate.ann_metadata["configuration_source"])


def routing_metrics(actual, gate, labels):
    forwarded = gate == BINARY_CODES["Attack"]
    np.testing.assert_array_equal(labels != "Normal", forwarded)
    attack = actual != "Normal"
    correct = actual == labels
    binary_correct = attack == forwarded
    if np.any(correct & ~binary_correct):
        raise RuntimeError("A correct cascade prediction requires a correct Stage 1 decision.")
    return {
        "forwarded_to_ann": int(forwarded.sum()),
        "true_attacks_blocked_at_stage1": int((attack & ~forwarded).sum()),
        "blocked_by_family": {family: int(((actual == family) & ~forwarded).sum()) for family in FAMILIES},
        "binary_correct_but_family_wrong": int((binary_correct & ~correct).sum()),
        "final_prediction_counts": {name: int((labels == name).sum()) for name in FINAL_CLASSES},
    }


def fit_and_inference(svm, ann, inference):
    return {
        "svm_fit_seconds": svm["fit_seconds"],
        "ann_fit_seconds": ann["fit_seconds"],
        "total_fit_seconds": svm["fit_seconds"] + ann["fit_seconds"],
        "inference": inference,
    }


def main():
    candidate = SVMANN41()
    base_svm, base_ann = read_json(BASELINE_SVM), read_json(BASELINE_ANN)
    check_config(candidate, base_svm, base_ann)
    torch.set_num_threads(base_ann["configuration"]["training"]["cpu_threads"])
    raw = raw_identities()
    validation_path = DATA / "validation.json"
    validation = read_json(validation_path)
    if (
        candidate.preprocessing["raw_sources"] != raw or validation["raw_sources"] != raw
        or validation["preprocessing_artifacts"] != candidate.preprocessing["artifacts"]
    ):
        raise ValueError("Run validation for the current 41-column preprocessing artifacts.")
    test = read_array("test", candidate.preprocessing)
    verify_split_labels(test)
    X = pd.DataFrame(test["X"], columns=FEATURES, copy=False)
    spec = SCHEMA["splits"]["test"]
    raw_test = read_split(ROOT / spec["file"], spec["delimiter"])
    np.testing.assert_array_equal(candidate.encode(raw_test).to_numpy(), test["X"], strict=True)

    binary, family = test["y_binary"], test["y_family"]
    attacks = binary == BINARY_CODES["Attack"]
    family_names = np.asarray(FAMILIES)
    actual = np.full(len(X), "Normal", dtype=object)
    actual[attacks] = family_names[family[attacks]]
    archived, old_X, original = load_baseline(test, actual, raw)

    baseline = TwoStageIDS()
    baseline_ANN_labels = family_names[baseline.ann.predict_encoded(old_X.iloc[attacks])]
    if classification_metrics(actual[attacks], baseline_ANN_labels, list(FAMILIES)) != archived["standalone_ann_true_attacks"]:
        raise ValueError("The frozen ANN does not reproduce its archived attack-only scores.")
    _, old_timing = benchmark("122-column SVM–ANN", baseline.predict_encoded, old_X, original)
    result, new_timing = benchmark("41-column SVM–ANN", candidate.predict_encoded, X)
    candidate_ANN_labels = family_names[candidate.predict_attack_families(X.iloc[attacks])]
    old_routing = routing_metrics(actual, original.stage1_codes, original.labels)
    if old_routing["final_prediction_counts"] != archived["routing"]["final_prediction_counts"]:
        raise ValueError("Baseline class counts do not reproduce the archive.")

    both = {
        "one_hot_122": {
            "stage1_binary": archived["stage1_binary"],
            "standalone_ann_true_attacks": archived["standalone_ann_true_attacks"],
            "complete_two_stage": archived["complete_two_stage"],
            "routing": old_routing,
            "support_vectors_by_class": base_svm["support_vectors_by_class"],
            "timing": fit_and_inference(base_svm, base_ann, old_timing),
        },
        "ordinal_41": {
            "stage1_binary": binary_metrics(binary, result.stage1_codes),
            "standalone_ann_true_attacks": classification_metrics(actual[attacks], candidate_ANN_labels, list(FAMILIES)),
            "complete_two_stage": classification_metrics(actual, result.labels, list(FINAL_CLASSES)),
            "routing": routing_metrics(actual, result.stage1_codes, result.labels),
            "support_vectors_by_class": candidate.svm_metadata["support_vectors_by_class"],
            "timing": fit_and_inference(candidate.svm_metadata, candidate.ann_metadata, new_timing),
        },
    }
    old_correct, new_correct = actual == original.labels, actual == result.labels
    report = {
        "test_records": len(X),
        "attack_only_test_records": int(attacks.sum()),
        **both,
        "paired_cascade": {
            "both_correct": int((old_correct & new_correct).sum()),
            "only_122_correct": int((old_correct & ~new_correct).sum()),
            "only_41_correct": int((~old_correct & new_correct).sum()),
            "neither_correct": int((~old_correct & ~new_correct).sum()),
            "different_final_labels": int((original.labels != result.labels).sum()),
            "different_binary_decisions": int((original.stage1_codes != result.stage1_codes).sum()),
        },
        "timing_protocol": {
            "warmup_passes": 1, "timed_passes": TIMED_PASSES, "statistic": "median",
            "scope": "Full encoded batch including binary prediction, routing, and ANN on forwarded rows",
            "torch_threads": torch.get_num_threads(),
        },
        "verification": {
            "raw_and_saved_41_column_features_match": True,
            "original_row_order_and_labels_match": True,
            "both_new_models_loaded_from_disk": True,
            "baseline_predictions_and_attack_only_scores_match_archive": True,
            "timed_predictions_repeat_exactly": True,
        },
        "artifacts": {
            "raw": raw, "preprocessing_metadata": identity(PREPROCESSING_METADATA),
            "preprocessing_validation": identity(validation_path),
            "baseline_metrics": identity(BASELINE / "metrics.json"),
            "baseline_predictions": identity(BASELINE / "predictions.csv"),
            "svm_41_model": candidate.svm_metadata["model"], "ann_41_model": candidate.ann_metadata["model"],
            "svm_41_training": identity(SVM_METADATA), "ann_41_training": identity(ANN_METADATA),
        },
        "environment": environment("numpy", "pandas", "scikit-learn", "scipy", "joblib", "torch", "matplotlib"),
    }
    old_ann_rows = np.full(len(X), "", dtype=object)
    new_ann_rows = np.full(len(X), "", dtype=object)
    old_ann_rows[attacks], new_ann_rows[attacks] = baseline_ANN_labels, candidate_ANN_labels
    rows = pd.DataFrame({
        "row_number": np.arange(1, len(X) + 1), "original_attack_label": test["attack_label"], "actual_class": actual,
        "svm_prediction_122": original.stage1_codes, "final_prediction_122": original.labels,
        "svm_prediction_41": result.stage1_codes, "final_prediction_41": result.labels,
        "standalone_ann_122": old_ann_rows, "standalone_ann_41": new_ann_rows,
    })
    if raw_identities() != raw:
        raise RuntimeError("Original dataset hashes changed during evaluation.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as temporary:
        staging = Path(temporary)
        rows.to_csv(staging / "paired_predictions.csv", index=False)
        write_json(staging / "metrics.json", report)
        write_comparison(staging, report)
        for path in staging.iterdir():
            path.replace(RESULTS / path.name)
    print(f"Wrote comparison of both encodings on {len(X):,} aligned holdout rows to {RESULTS}.", flush=True)


if __name__ == "__main__":
    main()
