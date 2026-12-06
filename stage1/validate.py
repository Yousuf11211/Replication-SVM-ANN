"""Verify the saved Stage 1 model on the held-out NSL-KDD test partition."""

import json
from time import perf_counter

import numpy as np
from sklearn.metrics import confusion_matrix

from preprocessing.nsl_kdd import BINARY_CODES, OUTPUT_DIR, ROOT, SCHEMA, encode_targets, read_split
from .artifacts import VALIDATION_PATH, class_counts, identity, load_encoded_split, write_json_atomic
from .inference import BinarySVM

PREDICTION_BATCH_SIZE = 2048


def main():
    svm = BinarySVM()
    config = svm.metadata["training_config"]
    fitted_params = svm.model.get_params()
    if any(fitted_params[name] != value for name, value in config["svc_parameters"].items()):
        raise RuntimeError("Saved SVC parameters differ from the recorded training configuration.")
    if svm.metadata["training_records"] != config["expected_train_shape"][0]:
        raise RuntimeError("Saved metadata does not describe a full training run.")
    test_path = OUTPUT_DIR / "test.npz"
    X, y = load_encoded_split(test_path, config["expected_test_shape"], svm.feature_names)
    spec = SCHEMA["splits"]["test"]
    raw_test_path = ROOT / spec["file"]
    raw = read_split(raw_test_path, spec["delimiter"])
    binary, _ = encode_targets(raw)
    np.testing.assert_array_equal(binary, y)
    np.testing.assert_array_equal(svm.encode(raw).to_numpy(), X.to_numpy())
    print(f"Model reloaded. Raw test transform exactly matches the saved {X.shape[1]} columns.", flush=True)

    started = perf_counter()
    predictions = np.concatenate([
        svm.predict_encoded(X.iloc[start:start + PREDICTION_BATCH_SIZE])
        for start in range(0, len(X), PREDICTION_BATCH_SIZE)
    ])
    predict_seconds = perf_counter() - started
    if predictions.shape != y.shape or not np.isin(predictions, list(BINARY_CODES.values())).all():
        raise RuntimeError("Saved SVC returned invalid predictions.")
    np.testing.assert_array_equal(svm.predict(raw.iloc[:64, ::-1]), predictions[:64])
    try:
        svm.predict_encoded(X.iloc[:64, ::-1])
    except ValueError:
        pass
    else:
        raise RuntimeError("Inference accepted incorrectly ordered encoded features.")

    normal, attack = BINARY_CODES["Normal"], BINARY_CODES["Attack"]
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[normal, attack]).ravel().tolist()
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    report = {
        "validation_status": "passed",
        "model": svm.metadata["model"],
        "test_array": identity(test_path),
        "raw_test_file": identity(raw_test_path),
        "test_shape": list(X.shape),
        "class_mapping": BINARY_CODES,
        "actual_counts": class_counts(y),
        "prediction_counts": class_counts(predictions),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "metrics": {
            "accuracy": (tn + tp) / len(y),
            "balanced_accuracy": (recall + specificity) / 2,
            "attack_precision": tp / (tp + fp) if tp + fp else 0.0,
            "attack_recall": recall,
            "attack_f1": 2 * tp / (2 * tp + fp + fn),
            "false_positive_rate": fp / (fp + tn),
            "false_negative_rate": fn / (fn + tp),
        },
        "checks": {
            "model_and_preprocessor_reload": True,
            "recorded_svc_parameters": True,
            "expected_feature_order": True,
            "raw_transform_matches_saved_test_array": True,
            "binary_predictions_only": True,
            "batch_prediction_size": PREDICTION_BATCH_SIZE,
            "raw_prediction_parity_rows": 64,
        },
        "batch_prediction_seconds": round(predict_seconds, 3),
    }
    write_json_atomic(VALIDATION_PATH, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
