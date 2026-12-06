# Controlled comparison of 122 and 41 SVM–ANN inputs

Both replications used the original 125,973 training rows and the same 22,544 holdout rows. The full pipeline routes SVM-predicted attacks only. Standalone ANN metrics use all 12,833 true attacks in the holdout.

| Metric | 122 columns | 41 columns | Change (41 minus 122) |
| --- | ---: | ---: | ---: |
| SVM binary accuracy | 74.49% | 75.97% | +1.49 pp |
| SVM attack precision | 92.21% | 97.27% | +5.06 pp |
| SVM attack recall | 60.27% | 59.46% | -0.81 pp |
| SVM attack F1 | 72.89% | 73.80% | +0.91 pp |
| SVM false-positive rate | 6.72% | 2.20% | -4.52 pp |
| SVM false-negative rate | 39.73% | 40.54% | +0.81 pp |
| ANN attack-only accuracy | 73.79% | 75.18% | +1.39 pp |
| ANN attack-only macro F1 | 52.88% | 53.61% | +0.73 pp |
| Two-stage accuracy | 71.46% | 74.40% | +2.94 pp |
| Two-stage macro precision | 58.53% | 64.93% | +6.40 pp |
| Two-stage macro recall | 46.91% | 48.75% | +1.84 pp |
| Two-stage macro F1 | 47.03% | 48.34% | +1.31 pp |
| Two-stage weighted F1 | 67.02% | 69.62% | +2.60 pp |
| SVM fit | 1,078.172 s | 474.986 s | -603.186 s |
| ANN fit | 1.478 s | 1.138 s | -0.340 s |
| Total fit | 1,079.650 s | 476.124 s | -603.526 s |
| Full encoded holdout inference (median) | 39.905 s | 19.902 s | -20.003 s |
| SVM support vectors (Normal) | 10,066 | 9,692 | -374 |
| SVM support vectors (Attack) | 10,062 | 9,692 | -370 |
| SVM support vectors (total) | 20,128 | 19,384 | -744 |
| True attacks blocked at Stage 1 | 5,099 | 5,203 | +104 |
| Rows forwarded to ANN | 8,387 | 7,844 | -543 |
| True attacks detected but assigned the wrong family | 683 | 355 | -328 |

Fit times show wall-clock training time for the models. The 122-column values are from the original metadata. Inference is measured on the same host for both variants as the median of three full encoded batches after one warm-up. Both models and routing are part of the timed prediction. Loading, preprocessing, and file I/O are outside the timed region.

## Full-pipeline recall, prediction counts, and missed attacks

| Class | Actual | Recall (122) | Recall (41) | Predicted (122) | Predicted (41) | Blocked (122) | Blocked (41) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 9,711 | 93.28% | 97.80% | 14,157 | 14,700 | — | — |
| DoS | 7,458 | 73.13% | 74.91% | 6,337 | 5,844 | 1,809 | 1,761 |
| R2L | 2,754 | 0.87% | 0.40% | 213 | 19 | 2,725 | 2,727 |
| U2R | 200 | 2.50% | 1.50% | 11 | 14 | 194 | 141 |
| Probe | 2,421 | 64.77% | 69.14% | 1,826 | 1,967 | 371 | 574 |

A blocked attack is a true attack predicted Normal by Stage 1. The full per-class table includes precision, recall, and F1 for both the standalone ANN and the complete pipeline. [Per-class metrics](per_class.csv)

The final predictions differ on 1,428 rows. The 122-column pipeline alone was correct on 304 rows, and the 41-column pipeline alone was correct on 967. [Paired rows and predictions](paired_predictions.csv)

![Accuracy and recall comparison](performance_comparison.png)

## Confusion matrices

The cells show counts, with actual classes on rows and predicted classes on columns. Color shows the share of each actual class.

![Binary, attack-only ANN, and complete pipeline confusion matrices](confusion_matrices.png)

## Relationship to Hussain et al. (2016)

- **Authors' published evaluation.** Table 9 reports 98.72% average accuracy for SVM, 86% for ANN, and 99.95% for the hybrid system under their experimental subset protocol. Section 5.1 describes format conversion and use of all 41 NSL-KDD attributes. The paper does not fully document categorical encoding. [Paper, sections 5–6 and Table 9](https://www.atlantis-press.com/article/25868734.pdf)
- **122-column replication.** Our frozen baseline uses expanded one-hot inputs on the original partitions. [Frozen evaluation](../../../results/two_stage/metrics.json)
- **41-column replication.** The experimental ordinal representation uses one standardized numeric column per category attribute. This encoding is a local choice. Both replications use the same training membership, labels, SVM parameters, ANN training configuration, and holdout. The reduced ANN input dimension changes the first layer's parameter count.

[Reproduction and assumptions](../README.md) · [Full metrics and provenance](metrics.json)
