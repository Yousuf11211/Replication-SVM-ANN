# Four-way NSL-KDD cascade comparison

All four pipelines used the same 22,544 held-out observations in saved order. The three frozen variants use archived predictions, verified against the reloaded models. Stage 2 receives only Stage 1 predicted attacks.

| Metric | SVM–ANN · 122 one-hot | SVM–ANN · 41 ordinal | XGBoost–XGBoost · 122 one-hot | XGBoost–XGBoost · 41 ordinal |
| --- | ---: | ---: | ---: | ---: |
| Five-class accuracy | 71.46% | 74.40% | 77.54% | 78.65% |
| Macro F1 | 0.4703 | 0.4834 | 0.5169 | 0.5392 |
| Binary attack recall | 60.27% | 59.46% | 66.06% | 68.07% |
| Binary false-positive rate | 6.72% | 2.20% | 2.84% | 2.89% |
| Binary false-negative rate | 39.73% | 40.54% | 33.94% | 31.93% |
| Stage 1 fit | 1,078.1720 s | 474.9863 s | 0.9287 s | 0.4534 s |
| Stage 2 fit | 1.4780 s | 1.1378 s | 1.6275 s | 0.8707 s |
| Total fit | 1,079.6500 s | 476.1241 s | 2.5563 s | 1.3241 s |
| Median holdout inference | 32.8992 s | 19.4492 s | 0.0226 s | 0.0212 s |

Fit durations come from the respective training metadata. Inference used one warm-up and three timed passes in the same evaluation session for all four pipelines. The timing includes both stages and routing on pre-encoded rows. Model loading, preprocessing, and file I/O are outside the timed region.

## Per-class recall

| Actual class | SVM–ANN · 122 one-hot | SVM–ANN · 41 ordinal | XGBoost–XGBoost · 122 one-hot | XGBoost–XGBoost · 41 ordinal |
| --- | ---: | ---: | ---: | ---: |
| Normal | 93.28% | 97.80% | 97.16% | 97.11% |
| DoS | 73.13% | 74.91% | 84.38% | 82.98% |
| R2L | 0.87% | 0.40% | 6.35% | 5.99% |
| U2R | 2.50% | 1.50% | 3.00% | 4.00% |
| Probe | 64.77% | 69.14% | 64.89% | 80.09% |

![Per-class recall](per_class_recall.png)

## Confusion matrices

Cells show counts and color shows the share of the actual class. The output directory also contains separate count CSVs for the binary gates and five-class pipelines.

![Four five-class confusion matrices](confusion_matrices.png)

## Algorithm and representation effects

Each row compares two pipelines while holding the other factor fixed. The final row shows whether the algorithm difference changes across representations. Score differences are in percentage points except macro F1.

| Contrast | Accuracy (pp) | Macro F1 | FPR (pp) | FNR (pp) |
| --- | ---: | ---: | ---: | ---: |
| Algorithm at 122 inputs (XGBoost minus SVM–ANN) | +6.08 | +0.0465 | -3.88 | -5.80 |
| Algorithm at 41 inputs (XGBoost minus SVM–ANN) | +4.25 | +0.0557 | +0.69 | -8.61 |
| Representation with SVM–ANN (41 minus 122) | +2.94 | +0.0131 | -4.52 | +0.81 |
| Representation with XGBoost (41 minus 122) | +1.11 | +0.0223 | +0.05 | -2.00 |
| Difference in algorithm effects (41 minus 122) | -1.83 | +0.0092 | +4.57 | -2.81 |

The algorithm comparison changes both learners in the cascade. The representation comparison changes both the column count and the encoding of three categorical features. These contrasts describe this holdout.

[Aligned rows and predictions](paired_predictions.csv) · [Full metrics and timing samples](metrics.json) · [Contrasts by metric](contrasts.csv) · [Training metadata](../models/training_metadata.json)
