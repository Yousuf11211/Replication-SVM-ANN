"""Generate the four-variant tables, plots, and controlled contrasts."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from xgboost_comparison.artifacts import CLASSES

VARIANTS = {
    "svm_ann_122": ("SVM–ANN · 122 one-hot", 122),
    "svm_ann_41": ("SVM–ANN · 41 ordinal", 41),
    "xgb_xgb_122": ("XGBoost–XGBoost · 122 one-hot", 122),
    "xgb_xgb_41": ("XGBoost–XGBoost · 41 ordinal", 41),
}
RATE_NAMES = {
    "accuracy": "Five-class accuracy", "macro_f1": "Macro F1", "attack_recall": "Binary attack recall",
    "false_positive_rate": "Binary false-positive rate", "false_negative_rate": "Binary false-negative rate",
}
CONTRASTS = {
    "algorithm_at_122": "Algorithm at 122 inputs (XGBoost minus SVM–ANN)",
    "algorithm_at_41": "Algorithm at 41 inputs (XGBoost minus SVM–ANN)",
    "representation_with_svm_ann": "Representation with SVM–ANN (41 minus 122)",
    "representation_with_xgboost": "Representation with XGBoost (41 minus 122)",
    "interaction": "Difference in algorithm effects (41 minus 122)",
}


def metric_values(run):
    return {"accuracy": run["accuracy"], "macro_f1": run["macro_f1"],
            **{key: run["binary_gate"][key] for key in ("attack_recall", "false_positive_rate", "false_negative_rate")},
            **{f"recall_{name}": run["per_class"][name]["recall"] for name in CLASSES}}


def calculate_contrasts(variants):
    svm122, svm41, xgb122, xgb41 = (metric_values(variants[key]) for key in VARIANTS)
    effects = {}
    for key in svm122:
        first, second = xgb122[key] - svm122[key], xgb41[key] - svm41[key]
        effects[key] = dict(zip(CONTRASTS, (first, second, svm41[key] - svm122[key],
                                           xgb41[key] - xgb122[key], second - first), strict=True))
    return effects


def plot_confusions(output, variants):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), layout="constrained")
    for ax, (key, (label, _)) in zip(axes.flat, VARIANTS.items(), strict=True):
        counts = np.asarray(variants[key]["confusion_matrix"]["counts"])
        values = counts / counts.sum(axis=1, keepdims=True)
        heat = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set(title=label, xlabel="Predicted class", ylabel="Actual class")
        for (row, col), count in np.ndenumerate(counts):
            ax.text(col, row, f"{count:,}", ha="center", va="center", color="white" if values[row, col] > 0.55 else "#162538")
    fig.colorbar(heat, ax=axes, label="Share of actual class", shrink=0.83, format=PercentFormatter(1))
    fig.savefig(output / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def plot_recall(output, variants):
    fig, ax = plt.subplots(figsize=(10.5, 4.7), layout="constrained")
    positions = np.arange(len(CLASSES))
    width = 0.18
    colors = ("#426b90", "#89a8bf", "#ad491a", "#e2a575")
    for i, ((key, (label, _)), color) in enumerate(zip(VARIANTS.items(), colors, strict=True)):
        scores = [variants[key]["per_class"][name]["recall"] for name in CLASSES]
        ax.bar(positions + (i - 1.5) * width, scores, width, color=color, label=label)
    ax.set_xticks(positions, CLASSES)
    ax.set(ylabel="Recall", ylim=(0, 1), title="Five-class holdout recall")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(output / "per_class_recall.png", dpi=180)
    plt.close(fig)


def table(*cells):
    return "| " + " | ".join(str(x) for x in cells) + " |"


def write_comparison(output, report):
    variants = report["variants"]
    effects = calculate_contrasts(variants)
    report["contrasts"] = effects
    summary, recalls = [], []
    for key, (label, count) in VARIANTS.items():
        run = variants[key]
        timing = run["timing"]
        rates = metric_values(run)
        summary.append({"variant": label, "feature_count": count, **{name: rates[name] for name in RATE_NAMES},
                        **{name: timing[name] for name in ("stage1_fit_seconds", "stage2_fit_seconds", "total_fit_seconds")},
                        "median_inference_seconds": timing["inference"]["batch_seconds"]})
        recalls.extend({"variant": label, "class": name, "recall": entry["recall"], "support": entry["support"]}
                       for name, entry in run["per_class"].items())
        pd.DataFrame(run["confusion_matrix"]["counts"], columns=CLASSES, index=CLASSES).to_csv(
            output / f"confusion_{key}.csv", index_label="actual"
        )
        gate = run["binary_gate"]["confusion_matrix"]
        pd.DataFrame([[gate["TN"], gate["FP"]], [gate["FN"], gate["TP"]]], columns=("Normal", "Attack"),
                     index=("Normal", "Attack")).to_csv(output / f"binary_confusion_{key}.csv", index_label="actual")
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(recalls).to_csv(output / "per_class_recall.csv", index=False)
    pd.DataFrame([{"metric": metric, **contrasts} for metric, contrasts in effects.items()]).to_csv(output / "contrasts.csv", index=False)
    plot_confusions(output, variants)
    plot_recall(output, variants)

    labels = [name for name, _ in VARIANTS.values()]
    summary_header = table("Metric", *labels)
    alignment = table("---", *("---:" for _ in labels))
    lines = ["# Four-way NSL-KDD cascade comparison", "",
             f"All four pipelines used the same {report['holdout_records']:,} held-out observations in saved order. "
             "The three frozen variants use archived predictions, verified against the reloaded models. "
             "Stage 2 receives only Stage 1 predicted attacks.", "", summary_header, alignment]
    for key, label in RATE_NAMES.items():
        values = [f"{row[key]:.4f}" if key == "macro_f1" else f"{row[key]:.2%}" for row in summary]
        lines.append(table(label, *values))
    for key, label in (("stage1_fit_seconds", "Stage 1 fit"), ("stage2_fit_seconds", "Stage 2 fit"),
                       ("total_fit_seconds", "Total fit"), ("median_inference_seconds", "Median holdout inference")):
        lines.append(table(label, *(f"{row[key]:,.4f} s" for row in summary)))
    lines.extend([
        "", "Fit durations come from the respective training metadata. Inference used one warm-up and three timed passes "
        "in the same evaluation session for all four pipelines. The timing includes both stages and routing on pre-encoded rows. "
        "Model loading, preprocessing, and file I/O are outside the timed region.", "",
        "## Per-class recall", "", table("Actual class", *labels), alignment,
    ])
    for name in CLASSES:
        lines.append(table(name, *(f"{variants[key]['per_class'][name]['recall']:.2%}" for key in VARIANTS)))
    lines.extend(["", "![Per-class recall](per_class_recall.png)", "", "## Confusion matrices", "",
                  "Cells show counts and color shows the share of the actual class. "
                  "The output directory also contains separate count CSVs for the binary gates and five-class pipelines.", "",
                  "![Four five-class confusion matrices](confusion_matrices.png)", "", "## Algorithm and representation effects", "",
                  "Each row compares two pipelines while holding the other factor fixed. The final row shows whether the "
                  "algorithm difference changes across representations. Score differences are in percentage points except macro F1.", "",
                  table("Contrast", "Accuracy (pp)", "Macro F1", "FPR (pp)", "FNR (pp)"), alignment])
    for key, label in CONTRASTS.items():
        lines.append(table(label, f"{100 * effects['accuracy'][key]:+.2f}", f"{effects['macro_f1'][key]:+.4f}",
                           f"{100 * effects['false_positive_rate'][key]:+.2f}", f"{100 * effects['false_negative_rate'][key]:+.2f}"))
    lines.extend([
        "", "The algorithm comparison changes both learners in the cascade. The representation comparison changes both the "
        "column count and the encoding of three categorical features. These contrasts describe this holdout.", "",
        "[Aligned rows and predictions](paired_predictions.csv) · [Full metrics and timing samples](metrics.json) · "
        "[Contrasts by metric](contrasts.csv) · [Training metadata](../models/training_metadata.json)", "",
    ])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
