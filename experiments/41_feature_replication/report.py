"""Write tables and scientific figures from the 41-vs-122 holdout evaluation."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .common import FAMILIES, FINAL_CLASSES

VARIANTS = ("one_hot_122", "ordinal_41")
NAMES = ("122 columns · one-hot", "41 columns · ordinal")
COLORS = ("#36688d", "#bd5428")
STAGES = (
    ("stage1_binary", "Binary SVM"),
    ("standalone_ann_true_attacks", "Standalone ANN on true attacks"),
    ("complete_two_stage", "Full SVM–ANN pipeline"),
)
SCORE_ROWS = (
    ("stage1_binary", "accuracy", "SVM binary accuracy"),
    ("stage1_binary", "attack_precision", "SVM attack precision"),
    ("stage1_binary", "attack_detection_rate", "SVM attack recall"),
    ("stage1_binary", "attack_f1", "SVM attack F1"),
    ("stage1_binary", "false_positive_rate", "SVM false-positive rate"),
    ("stage1_binary", "false_negative_rate", "SVM false-negative rate"),
    ("standalone_ann_true_attacks", "accuracy", "ANN attack-only accuracy"),
    ("standalone_ann_true_attacks", "macro_f1", "ANN attack-only macro F1"),
    ("complete_two_stage", "accuracy", "Two-stage accuracy"),
    ("complete_two_stage", "macro_precision", "Two-stage macro precision"),
    ("complete_two_stage", "macro_recall", "Two-stage macro recall"),
    ("complete_two_stage", "macro_f1", "Two-stage macro F1"),
    ("complete_two_stage", "weighted_f1", "Two-stage weighted F1"),
)


def summary_rows(variants):
    rows = [(title, "rate", *(run[stage][key] for run in variants)) for stage, key, title in SCORE_ROWS]
    for key, label in (("svm_fit_seconds", "SVM fit"), ("ann_fit_seconds", "ANN fit"), ("total_fit_seconds", "Total fit")):
        rows.append((label, "seconds", *(run["timing"][key] for run in variants)))
    rows.append(("Full encoded holdout inference (median)", "seconds", *(run["timing"]["inference"]["seconds"] for run in variants)))
    for label in ("Normal", "Attack"):
        rows.append((f"SVM support vectors ({label})", "count", *(run["support_vectors_by_class"][label] for run in variants)))
    rows.append(("SVM support vectors (total)", "count", *(sum(run["support_vectors_by_class"].values()) for run in variants)))
    for key, label in (("true_attacks_blocked_at_stage1", "True attacks blocked at Stage 1"),
                       ("forwarded_to_ann", "Rows forwarded to ANN"),
                       ("binary_correct_but_family_wrong", "True attacks detected but assigned the wrong family")):
        rows.append((label, "count", *(run["routing"][key] for run in variants)))
    return rows


def class_rows(variants):
    rows = []
    for stage, title in STAGES[1:]:
        classes = FAMILIES if stage == "standalone_ann_true_attacks" else FINAL_CLASSES
        for name in classes:
            first, second = (run[stage]["per_class"][name] for run in variants)
            old_route, new_route = (run["routing"] for run in variants)
            cascade = stage == "complete_two_stage"
            rows.append({
                "stage": title, "class": name, "support": first["support"],
                **{f"{metric}_122": first[metric] for metric in ("precision", "recall", "f1")},
                **{f"{metric}_41": second[metric] for metric in ("precision", "recall", "f1")},
                "predicted_122": old_route["final_prediction_counts"][name] if cascade else None,
                "predicted_41": new_route["final_prediction_counts"][name] if cascade else None,
                "blocked_at_stage1_122": old_route["blocked_by_family"].get(name) if cascade else None,
                "blocked_at_stage1_41": new_route["blocked_by_family"].get(name) if cascade else None,
            })
    return rows


def confusion(stage, run):
    result = run[stage]["confusion_matrix"]
    if stage == "stage1_binary":
        return ("Normal", "Attack"), [[result["TN"], result["FP"]], [result["FN"], result["TP"]]]
    return result["class_order"], result["counts"]


def write_confusion(output, variants):
    fig, axes = plt.subplots(3, 2, figsize=(11, 13), layout="constrained")
    for (stage, title), pair in zip(STAGES, axes):
        for ax, key, name, run in zip(pair, VARIANTS, NAMES, variants):
            classes, counts = confusion(stage, run)
            pd.DataFrame(counts, index=classes, columns=classes).to_csv(
                output / f"confusion_{stage}_{key}.csv", index_label="actual"
            )
            counts = np.asarray(counts)
            shares = counts / counts.sum(axis=1, keepdims=True)
            heat = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(classes)), classes)
            ax.set_yticks(range(len(classes)), classes)
            ax.set_title(f"{title}\n{name}")
            ax.set_xlabel("Predicted class")
            for (row, column), count in np.ndenumerate(counts):
                color = "white" if shares[row, column] > 0.55 else "#142538"
                ax.text(column, row, f"{count:,}", color=color, ha="center", va="center")
        pair[0].set_ylabel("Actual class")
    fig.colorbar(heat, ax=axes, label="Share of actual class", format=PercentFormatter(1), shrink=0.75)
    fig.savefig(output / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def group_bars(ax, series, labels, title):
    width = 0.34
    positions = np.arange(len(labels))
    for index, (scores, name, color) in enumerate(zip(series, NAMES, COLORS)):
        ax.bar(positions + (index - 0.5) * width, scores, width, label=name, color=color)
    ax.set_xticks(positions, labels)
    ax.set(title=title, ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.23)


def write_performance(output, variants):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained", sharey=True)
    group_bars(axes[0], [[run[stage]["accuracy"] for stage, _ in STAGES] for run in variants],
               ("Binary SVM", "Attack-only ANN", "Full pipeline"), "Accuracy by evaluation")
    group_bars(axes[1], [[run["complete_two_stage"]["per_class"][name]["recall"] for name in FINAL_CLASSES]
                        for run in variants], FINAL_CLASSES, "Full-pipeline recall by class")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(output / "performance_comparison.png", dpi=180)
    plt.close(fig)


def table_row(*cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def write_comparison(output, metrics):
    variants = [metrics[key] for key in VARIANTS]
    summary = summary_rows(variants)
    classes = class_rows(variants)
    pd.DataFrame([(*row, row[-1] - row[-2]) for row in summary], columns=[
        "metric", "unit", "one_hot_122", "ordinal_41", "delta_41_minus_122",
    ]).to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(classes).to_csv(output / "per_class.csv", index=False)
    write_confusion(output, variants)
    write_performance(output, variants)

    text = [
        "# Controlled comparison of 122 and 41 SVM–ANN inputs", "",
        f"Both replications used the original 125,973 training rows and the same {metrics['test_records']:,} holdout rows. "
        f"The full pipeline routes SVM-predicted attacks only. Standalone ANN metrics use all "
        f"{metrics['attack_only_test_records']:,} true attacks in the holdout.", "",
        "| Metric | 122 columns | 41 columns | Change (41 minus 122) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, unit, first, second in summary:
        if unit == "rate":
            values = (f"{first:.2%}", f"{second:.2%}", f"{100 * (second - first):+.2f} pp")
        elif unit == "seconds":
            values = (f"{first:,.3f} s", f"{second:,.3f} s", f"{second - first:+,.3f} s")
        else:
            values = (f"{first:,}", f"{second:,}", f"{second - first:+,}")
        text.append(table_row(label, *values))

    text.extend([
        "", "Fit times show wall-clock training time for the models. The 122-column values are from the original metadata. "
        "Inference is measured on the same host for both variants as the median of three full encoded batches after one warm-up. "
        "Both models and routing are part of the timed prediction. Loading, preprocessing, and file I/O are outside the timed region.",
        "", "## Full-pipeline recall, prediction counts, and missed attacks", "",
        "| Class | Actual | Recall (122) | Recall (41) | Predicted (122) | Predicted (41) | Blocked (122) | Blocked (41) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in classes:
        if row["predicted_122"] is None:
            continue
        blocked = [f"{row[key]:,}" if row[key] is not None else "—" for key in ("blocked_at_stage1_122", "blocked_at_stage1_41")]
        text.append(table_row(row["class"], f"{row['support']:,}", f"{row['recall_122']:.2%}", f"{row['recall_41']:.2%}",
                              f"{row['predicted_122']:,}", f"{row['predicted_41']:,}", *blocked))
    pair = metrics["paired_cascade"]
    text.extend([
        "", "A blocked attack is a true attack predicted Normal by Stage 1. The full per-class table includes precision, recall, "
        "and F1 for both the standalone ANN and the complete pipeline. [Per-class metrics](per_class.csv)", "",
        f"The final predictions differ on {pair['different_final_labels']:,} rows. The 122-column pipeline alone was correct on "
        f"{pair['only_122_correct']:,} rows, and the 41-column pipeline alone was correct on {pair['only_41_correct']:,}. "
        "[Paired rows and predictions](paired_predictions.csv)", "",
        "![Accuracy and recall comparison](performance_comparison.png)", "",
        "## Confusion matrices", "",
        "The cells show counts, with actual classes on rows and predicted classes on columns. Color shows the share of each actual class.",
        "", "![Binary, attack-only ANN, and complete pipeline confusion matrices](confusion_matrices.png)", "",
        "## Relationship to Hussain et al. (2016)", "",
        "- **Authors' published evaluation.** Table 9 reports 98.72% average accuracy for SVM, 86% for ANN, and 99.95% for the "
        "hybrid system under their experimental subset protocol. Section 5.1 describes format conversion and use of all 41 NSL-KDD "
        "attributes. The paper does not fully document categorical encoding. [Paper, sections 5–6 and Table 9](https://www.atlantis-press.com/article/25868734.pdf)",
        "- **122-column replication.** Our frozen baseline uses expanded one-hot inputs on the original partitions. "
        "[Frozen evaluation](../../../results/two_stage/metrics.json)",
        "- **41-column replication.** The experimental ordinal representation uses one standardized numeric column per category "
        "attribute. This encoding is a local choice. Both replications use the same training membership, labels, SVM parameters, "
        "ANN training configuration, and holdout. The reduced ANN input dimension changes the first layer's parameter count.",
        "", "[Reproduction and assumptions](../README.md) · [Full metrics and provenance](metrics.json)", "",
    ])
    (output / "report.md").write_text("\n".join(text), encoding="utf-8")
