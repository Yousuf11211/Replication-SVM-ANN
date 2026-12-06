"""Write the holdout comparison tables and figures from the evaluated predictions."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .artifacts import CLASSES

MODEL_LABELS = ("Replicated SVM–ANN", "XGBoost–XGBoost")
MODEL_KEYS = ("baseline", "xgboost")
COLORS = ("#376a91", "#c15e30")
OVERALL_METRICS = {
    "accuracy": "Five-class accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro F1",
    "weighted_f1": "Weighted F1",
}
GATE_METRICS = {
    "attack_recall": "Attack recall",
    "false_positive_rate": "False-positive rate",
    "false_negative_rate": "False-negative rate",
}


def write_confusion_fig(output, reports):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained", sharey=True)
    for ax, model, title in zip(axes, reports, MODEL_LABELS):
        counts = np.asarray(model["confusion_matrix"]["counts"])
        shares = counts / counts.sum(axis=1, keepdims=True)
        heat = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set(xlabel="Predicted class", title=title)
        for (row, column), count in np.ndenumerate(counts):
            color = "white" if shares[row, column] > 0.55 else "#162538"
            ax.text(column, row, f"{count:,}", color=color, ha="center", va="center")
    axes[0].set_ylabel("Actual class")
    fig.suptitle("Five-class confusion matrices on KDDTest+")
    fig.colorbar(heat, ax=axes, label="Share of actual class", format=PercentFormatter(1), shrink=0.85)
    fig.savefig(output / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def write_metrics_fig(output, reports):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained", sharey=True)
    width = 0.35
    for index, (model, name, color) in enumerate(zip(reports, MODEL_LABELS, COLORS)):
        offset = (index - 0.5) * width
        axes[0].bar(np.arange(len(CLASSES)) + offset, [model["per_class"][c]["f1"] for c in CLASSES],
                    width, label=name, color=color)
        axes[1].bar(np.arange(len(GATE_METRICS)) + offset, [model["binary_gate"][k] for k in GATE_METRICS],
                    width, label=name, color=color)
    axes[0].set_xticks(range(len(CLASSES)), CLASSES)
    axes[0].set(title="End-to-end F1 by class", ylabel="F1 or rate")
    axes[1].set_xticks(range(len(GATE_METRICS)), ["Attack recall", "False-positive\nrate", "False-negative\nrate"])
    axes[1].set_title("Stage 1 binary gate")
    for ax in axes:
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(output / "class_and_gate_metrics.png", dpi=180)
    plt.close(fig)


def table_header(columns):
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(columns) - 1)) + " |"]


def table_row(*cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def write_report(output, report, training):
    baseline, candidate = (report[key] for key in MODEL_KEYS)
    reports = (baseline, candidate)
    overall = []
    for names, first, second in (
        (OVERALL_METRICS, baseline, candidate),
        (GATE_METRICS, baseline["binary_gate"], candidate["binary_gate"]),
    ):
        for key, title in names.items():
            overall.append({"metric": title, "svm_ann": first[key], "xgboost_xgboost": second[key],
                            "delta_xgboost_minus_svm_ann": second[key] - first[key]})
    pd.DataFrame(overall).to_csv(output / "overall_metrics.csv", index=False)
    class_rows = []
    for class_name in CLASSES:
        row = {"class": class_name, "support": baseline["per_class"][class_name]["support"]}
        for prefix, model in zip(("svm_ann", "xgboost"), reports):
            for key in ("precision", "recall", "f1"):
                row[f"{prefix}_{key}"] = model["per_class"][class_name][key]
            row[f"{prefix}_predictions"] = model["prediction_counts"][class_name]
        class_rows.append(row)
    pd.DataFrame(class_rows).to_csv(output / "per_class_metrics.csv", index=False)
    for filename, model in zip(("svm_ann_confusion_matrix.csv", "xgboost_confusion_matrix.csv"), reports):
        pd.DataFrame(model["confusion_matrix"]["counts"], index=CLASSES, columns=CLASSES).to_csv(
            output / filename, index_label="actual"
        )
    paired = report["paired_comparison"]
    pd.DataFrame(paired["predicted_label_crosstab"]["counts"], index=CLASSES, columns=CLASSES).to_csv(
        output / "prediction_agreement_matrix.csv", index_label="SVM–ANN predicted class"
    )
    write_confusion_fig(output, reports)
    write_metrics_fig(output, reports)

    config = training["configuration"]
    text = [
        "# SVM–ANN and XGBoost–XGBoost on the same NSL-KDD holdout", "",
        f"Both cascades were scored on the **{report['holdout_records']:,} original KDDTest+ rows** in saved order. "
        f"They use the same {config['feature_count']} ordered features, {config['training_records']:,} binary training rows, "
        f"{config['attack_training_records']:,} attack-family training rows, and target mappings. Only rows predicted "
        "as Attack by Stage 1 enter Stage 2.", "",
        "## Holdout scores", "",
        *table_header(("Metric", *MODEL_LABELS, "Change (percentage points)")),
    ]
    for row in overall:
        text.append(table_row(row["metric"], f"{row['svm_ann']:.2%}", f"{row['xgboost_xgboost']:.2%}",
                              f"{100 * row['delta_xgboost_minus_svm_ann']:+.2f}"))
    text.extend([
        "", "Macro scores give each class equal weight. Weighted F1 uses actual class counts. Binary rates treat Attack as positive.",
        "", "## Performance by class", "",
        *table_header(("Class", "Actual", "SVM–ANN precision", "Recall", "F1", "Predicted",
                       "XGBoost precision", "Recall", "F1", "Predicted")),
    ])
    for row in class_rows:
        values = [row["class"], f"{row['support']:,}"]
        for prefix in ("svm_ann", "xgboost"):
            values.extend(f"{row[f'{prefix}_{key}']:.4f}" for key in ("precision", "recall", "f1"))
            values.append(f"{row[f'{prefix}_predictions']:,}")
        text.append(table_row(*values))
    text.extend([
        "", "![Per-class F1 and binary gate metrics](class_and_gate_metrics.png)",
        "", "## Confusion matrices", "",
        "Rows show actual class and columns show predicted class. Colors indicate the share of each actual class.",
        "", "![Five-class confusion matrices](confusion_matrices.png)",
        "", "[SVM–ANN counts](svm_ann_confusion_matrix.csv) · [XGBoost–XGBoost counts](xgboost_confusion_matrix.csv)",
        "", "## Paired prediction comparison", "",
        *table_header(("Outcome", "Records")),
    ])
    for name, title in (
        ("same_final_label", "Same final prediction"), ("different_final_label", "Different final prediction"),
        ("different_binary_decision", "Different Stage 1 decision"), ("both_correct", "Both correct"),
        ("only_svm_ann_correct", "Only SVM–ANN correct"), ("only_xgboost_correct", "Only XGBoost–XGBoost correct"),
        ("both_incorrect", "Both incorrect"),
    ):
        text.append(table_row(title, f"{paired[name]:,}"))
    text.extend([
        "", "[Aligned predictions for every test row](paired_predictions.csv) · "
        "[Crosstab of predicted classes](prediction_agreement_matrix.csv)",
        "", "## Wall-clock time", "",
        *table_header(("Measurement", *MODEL_LABELS)),
    ])
    timing = report["timing"]
    for name, label in (("stage1_fit_seconds", "Stage 1 fit"), ("stage2_fit_seconds", "Stage 2 fit"),
                        ("total_fit_seconds", "Total fit")):
        text.append(table_row(label, *(f"{timing[key][name]:,.3f} s" for key in MODEL_KEYS)))
    infer = [timing[key]["inference"] for key in MODEL_KEYS]
    text.append(table_row("Warm inference on full encoded holdout", *(
        f"{item['batch_seconds']:.4f} s" if item else "Unavailable" for item in infer
    )))
    text.extend([
        "", "SVM–ANN fit durations come from its archived training metadata. The XGBoost durations exclude matrix "
        "construction and serialization. Fit timings are descriptive because the original runtime and implementations may differ. "
        f"Inference is the median of {timing['timed_runs']} timed passes after one warm-up. Both stages and routing are included. "
        "Model loading, preprocessing, and file I/O are outside the timed region.",
    ])
    if infer[0]:
        text.extend(["", "The SVM–ANN timing used the frozen models in memory in the same evaluation session and "
                     "verified every prediction against the archive."])
    else:
        text.extend(["", "The archived evaluation has no SVM–ANN inference timing. The optional in-memory benchmark "
                     "was omitted for this run."])

    text.extend([
        "", "## Experiment scope", "",
        "- **Hussain et al. (2016)** describe a binary SVM followed by a four-family ANN, using 41 inputs and "
        "their experimental subsets. [Published method and evaluation](https://www.atlantis-press.com/article/25868734.pdf)",
        "- **Approximate SVM–ANN replication** uses the saved scikit-learn SVM, PyTorch ANN, expanded features, and "
        "the complete NSL-KDD partitions. [Frozen evaluation](../two_stage/metrics.json)",
        f"- **XGBoost NSL-KDD comparison** uses {config['binary']['rounds']} binary rounds and {config['multiclass']['rounds']} "
        f"multiclass rounds with seed {config['shared_parameters']['seed']}. The holdout was reserved for evaluation. "
        "Training used the original class distributions with unit weighting.",
        "- **Existing research system** uses 120 features and 15 attack categories. The two boosting-round counts "
        "are the settings carried over from that system. The hyperparameters in this report describe the NSL-KDD experiment.",
        "", "[Configuration and reproduction](../../xgboost_comparison/README.md) · "
        "[Training and reload metadata](../../models/xgboost_comparison/training_metadata.json) · "
        "[Full metrics and timing samples](metrics.json)", "",
    ])
    (output / "report.md").write_text("\n".join(text), encoding="utf-8")
