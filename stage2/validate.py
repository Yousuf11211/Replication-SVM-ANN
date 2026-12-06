"""Evaluate the saved Stage 2 ANN on ground-truth attacks from KDDTest+."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from preprocessing.nsl_kdd import (
    BINARY_CODES, FAMILY_CODES, OUTPUT_DIR, ROOT, SCHEMA, encode_targets, read_split, write_json,
)
from .artifacts import CLASS_CODES, CLASS_NAMES, VALIDATION_PATH, class_counts, identity
from .inference import AttackANN

BATCH_SIZE = 2048


def main():
    ann = AttackANN()
    torch.set_num_threads(ann.metadata["configuration"]["training"]["cpu_threads"])
    test_path = OUTPUT_DIR / "test.npz"
    with np.load(test_path, allow_pickle=False) as saved:
        X, binary, family = saved["X"], saved["y_binary"], saved["y_family"]
    spec = SCHEMA["splits"]["test"]
    if X.shape != (spec["rows"], len(ann.feature_names)):
        raise ValueError(f"Unexpected held-out Phase 1 feature shape {X.shape}.")

    raw_path = ROOT / spec["file"]
    raw = read_split(raw_path, spec["delimiter"])
    raw_binary, raw_family = encode_targets(raw)
    np.testing.assert_array_equal(binary, raw_binary)
    np.testing.assert_array_equal(family, raw_family)

    attacks = binary == BINARY_CODES["Attack"]
    y = family[attacks]
    if not np.array_equal(np.unique(y), CLASS_CODES):
        raise ValueError("Held-out attacks must include all four family labels.")
    encoded = pd.DataFrame(X[attacks], columns=ann.feature_names, copy=False)
    raw_attacks = raw.loc[attacks]
    np.testing.assert_array_equal(ann.encode(raw_attacks).to_numpy(), encoded.to_numpy())

    started = perf_counter()
    predictions = np.concatenate([
        ann.predict_encoded(encoded.iloc[start:start + BATCH_SIZE])
        for start in range(0, len(encoded), BATCH_SIZE)
    ])
    predict_seconds = perf_counter() - started
    if predictions.shape != y.shape or not np.isin(predictions, CLASS_CODES).all():
        raise RuntimeError("ANN returned invalid family predictions.")
    np.testing.assert_array_equal(ann.predict(raw_attacks.iloc[:64, ::-1]), predictions[:64])
    try:
        ann.predict_encoded(encoded.iloc[:64, ::-1])
    except ValueError:
        pass
    else:
        raise RuntimeError("ANN inference accepted incorrectly ordered encoded features.")

    matrix = confusion_matrix(y, predictions, labels=CLASS_CODES)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=CLASS_CODES, zero_division=0
    )
    report = {
        "validation_status": "passed",
        "model": ann.metadata["model"],
        "test_array": identity(test_path),
        "raw_test_file": identity(raw_path),
        "selection": "Ground-truth Attack rows from the held-out test split",
        "test_shape": list(encoded.shape),
        "class_mapping": FAMILY_CODES,
        "prediction_counts": class_counts(predictions),
        "accuracy": float(np.mean(predictions == y)),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {
                "support": int(support[i]),
                "correct": int(matrix[i, i]),
                "recall": float(recall[i]),
                "precision": float(precision[i]),
                "f1": float(f1[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": {
            "row_actual_and_column_predicted_order": CLASS_NAMES,
            "counts": matrix.tolist(),
        },
        "verification": {
            "checkpoint_and_preprocessor_reloaded": True,
            "phase1_transform_matches_saved_test_array": True,
            "prediction_codes_valid": True,
            "encoded_order_checked": True,
            "raw_prediction_parity_rows": 64,
            "batch_size": BATCH_SIZE,
        },
        "batch_prediction_seconds": round(predict_seconds, 3),
    }
    with TemporaryDirectory(dir=VALIDATION_PATH.parent) as temporary:
        staged = Path(temporary) / VALIDATION_PATH.name
        write_json(staged, report)
        staged.replace(VALIDATION_PATH)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
