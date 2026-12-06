"""Evaluate the frozen SVM–ANN cascade on all 22,544 KDDTest+ rows."""

from importlib.metadata import version
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch

from preprocessing.nsl_kdd import (
    BINARY_CODES, CATEGORICAL_FEATURES, FEATURES, LABELS, OUTPUT_DIR, ROOT, SCHEMA,
    encode_targets, read_split, write_json,
)
from stage1.artifacts import METADATA_PATH as SVM_METADATA_PATH
from stage2.artifacts import METADATA_PATH as ANN_METADATA_PATH, identity
from .predict import FAMILIES, FINAL_CLASSES, TwoStageIDS

RESULTS_DIR = ROOT / "results" / "two_stage"


def classification_metrics(actual, predicted, classes):
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=classes, zero_division=0
    )
    matrix = confusion_matrix(actual, predicted, labels=classes)
    return {
        "records": len(actual),
        "accuracy": float(np.mean(actual == predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
        "confusion_matrix": {"class_order": classes, "counts": matrix.tolist()},
    }


def binary_metrics(actual, gate):
    normal, attack = BINARY_CODES["Normal"], BINARY_CODES["Attack"]
    tn, fp, fn, tp = confusion_matrix(actual, gate, labels=[normal, attack]).ravel().tolist()
    return {
        "records": len(actual),
        "accuracy": (tn + tp) / len(actual),
        "attack_precision": tp / (tp + fp) if tp + fp else 0.0,
        "attack_f1": 2 * tp / (2 * tp + fp + fn),
        "attack_detection_rate": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (tp + fn),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
    }


def write_confusion_matrix(output, matrix):
    table = pd.DataFrame(matrix, index=FINAL_CLASSES, columns=FINAL_CLASSES)
    table.index.name = "actual"
    table.to_csv(output / "confusion_matrix.csv")

    counts = table.to_numpy()
    shares = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.0), layout="constrained")
    heatmap = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(FINAL_CLASSES)), FINAL_CLASSES)
    ax.set_yticks(range(len(FINAL_CLASSES)), FINAL_CLASSES)
    ax.set(xlabel="Predicted class", ylabel="Actual class", title="SVM–ANN confusion matrix · KDDTest+")
    for (row, column), count in np.ndenumerate(counts):
        color = "white" if shares[row, column] > 0.55 else "#142538"
        ax.text(column, row, f"{count:,}", color=color, ha="center", va="center")
    fig.colorbar(heatmap, ax=ax, label="Share of actual class", format=PercentFormatter(1))
    fig.savefig(output / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def main():
    ids = TwoStageIDS()
    torch.set_num_threads(ids.ann.metadata["configuration"]["training"]["cpu_threads"])
    spec = SCHEMA["splits"]["test"]
    raw_test_path = ROOT / spec["file"]
    encoded_test_path = OUTPUT_DIR / "test.npz"
    raw = read_split(raw_test_path, spec["delimiter"])
    if len(raw) != spec["rows"]:
        raise ValueError(f"Expected {spec['rows']:,} held-out rows, found {len(raw):,}.")
    encoded = ids.svm.encode(raw.loc[:, FEATURES])
    with np.load(encoded_test_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(encoded.to_numpy(), saved["X"])
    print(f"Both models loaded. Scoring {len(encoded):,} rows in the saved feature order.", flush=True)
    result = ids.predict_encoded(encoded)

    binary, family = encode_targets(raw)
    with np.load(encoded_test_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(binary, saved["y_binary"])
        np.testing.assert_array_equal(family, saved["y_family"])
    true_attacks = binary == BINARY_CODES["Attack"]
    family_names = np.asarray(FAMILIES)
    actual = np.full(len(raw), "Normal", dtype=object)
    actual[true_attacks] = family_names[family[true_attacks]]

    binary_report = binary_metrics(binary, result.stage1_codes)
    final_correct = result.labels == actual
    gate_correct = result.stage1_codes == binary
    forwarded = result.stage1_codes == BINARY_CODES["Attack"]
    if not np.array_equal(result.labels != "Normal", forwarded) or np.any(final_correct & ~gate_correct):
        raise RuntimeError("Cascade predictions violated the binary gating accuracy bound.")
    complete = classification_metrics(actual, result.labels, FINAL_CLASSES)
    complete["binary_detection"] = {
        name: binary_report[name]
        for name in ("attack_detection_rate", "false_positive_rate", "false_negative_rate")
    }
    standalone_predictions = family_names[ids.ann.predict_encoded(encoded.loc[true_attacks])]
    standalone = classification_metrics(actual[true_attacks], standalone_predictions, FAMILIES)

    routing = {
        "total_input_records": len(raw),
        "svm_predicted_normal": int((~forwarded).sum()),
        "forwarded_to_ann": int(forwarded.sum()),
        "final_prediction_counts": {
            name: int((result.labels == name).sum()) for name in FINAL_CLASSES
        },
    }
    report = {
        "stage1_binary": binary_report,
        "standalone_ann_true_attacks": standalone,
        "complete_two_stage": complete,
        "routing": routing,
        "gating_bound": {
            "verified": True,
            "stage1_binary_correct_records": int(gate_correct.sum()),
            "end_to_end_correct_records": int(final_correct.sum()),
            "binary_correct_but_family_wrong": int((gate_correct & ~final_correct).sum()),
        },
        "artifacts": {
            "raw_test": identity(raw_test_path),
            "encoded_test": identity(encoded_test_path),
            "svm": ids.svm.metadata["model"],
            "svm_metadata": identity(SVM_METADATA_PATH),
            "svm_training_data": ids.svm.metadata["training_array"],
            "ann": ids.ann.metadata["model"],
            "ann_metadata": identity(ANN_METADATA_PATH),
            "ann_training_data": ids.ann.metadata["training_array"],
            "phase1": ids.svm.metadata["preprocessing_artifacts"],
        },
        "feature_mapping": {
            "raw_input_order": FEATURES,
            "encoded_column_order": ids.feature_names,
            "encoded_columns_by_source_feature": {
                name: [column for column in ids.feature_names if column.startswith(f"{name}_")]
                if name in CATEGORICAL_FEATURES else [name]
                for name in FEATURES
            },
        },
        "label_mapping": LABELS,
        "model_configuration": {
            "svm": ids.svm.metadata["training_config"],
            "ann": ids.ann.metadata["configuration"],
        },
        "package_versions": {
            name: version(name)
            for name in ("torch", "scikit-learn", "numpy", "pandas", "scipy", "joblib", "matplotlib")
        },
        "python_version": platform.python_version(),
        "replication_assumptions": [
            "The original complete KDDTest+ partition is the common test set for Stage 1 and the cascade.",
            "The saved Phase 1 encoder expands 41 input attributes to 122 ordered features.",
            "Stage 1 is scikit-learn LIBSVM SVC with RBF, gamma 0.0001, and assumed C 1.0.",
            "Stage 2 approximates the paper's hidden setting with one 35-unit tanh layer and uses PyTorch Rprop.",
            "Standalone ANN metrics use the true attack rows, while cascade routing uses SVM decisions.",
        ],
    }
    rows = pd.DataFrame({
        "row_number": np.arange(1, len(raw) + 1),
        "original_attack_label": raw["attack_label"].to_numpy(),
        "actual_class": actual,
        "svm_prediction": result.stage1_codes,
        "forwarded_to_ann": forwarded,
        "final_prediction": result.labels,
    })
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULTS_DIR) as temporary:
        output = Path(temporary)
        write_confusion_matrix(output, complete["confusion_matrix"]["counts"])
        rows.to_csv(output / "predictions.csv", index=False)
        write_json(output / "metrics.json", report)
        for filename in ("confusion_matrix.csv", "confusion_matrix.png", "predictions.csv", "metrics.json"):
            (output / filename).replace(RESULTS_DIR / filename)
    print(f"Saved evaluation to {RESULTS_DIR}. Five-class accuracy {complete['accuracy']:.2%}.", flush=True)


if __name__ == "__main__":
    main()
