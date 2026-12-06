# SVM–ANN and XGBoost–XGBoost on the same NSL-KDD holdout

Both cascades were scored on the **22,544 original KDDTest+ rows** in saved order. They use the same 122 ordered features, 125,973 binary training rows, 58,630 attack-family training rows, and target mappings. Only rows predicted as Attack by Stage 1 enter Stage 2.

## Holdout scores

| Metric | Replicated SVM–ANN | XGBoost–XGBoost | Change (percentage points) |
| --- | ---: | ---: | ---: |
| Five-class accuracy | 71.46% | 77.54% | +6.08 |
| Macro precision | 58.53% | 81.06% | +22.53 |
| Macro recall | 46.91% | 51.16% | +4.25 |
| Macro F1 | 47.03% | 51.69% | +4.65 |
| Weighted F1 | 67.02% | 73.44% | +6.41 |
| Attack recall | 60.27% | 66.06% | +5.80 |
| False-positive rate | 6.72% | 2.84% | -3.88 |
| False-negative rate | 39.73% | 33.94% | -5.80 |

Macro scores give each class equal weight. Weighted F1 uses actual class counts. Binary rates treat Attack as positive.

## Performance by class

| Class | Actual | SVM–ANN precision | Recall | F1 | Predicted | XGBoost precision | Recall | F1 | Predicted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 9,711 | 0.6398 | 0.9328 | 0.7590 | 14,157 | 0.6842 | 0.9716 | 0.8029 | 13,790 |
| DoS | 7,458 | 0.8607 | 0.7313 | 0.7907 | 6,337 | 0.9641 | 0.8438 | 0.9000 | 6,527 |
| R2L | 2,754 | 0.1127 | 0.0087 | 0.0162 | 213 | 0.9669 | 0.0635 | 0.1193 | 181 |
| U2R | 200 | 0.4545 | 0.0250 | 0.0474 | 11 | 0.6667 | 0.0300 | 0.0574 | 9 |
| Probe | 2,421 | 0.8587 | 0.6477 | 0.7384 | 1,826 | 0.7712 | 0.6489 | 0.7048 | 2,037 |

![Per-class F1 and binary gate metrics](class_and_gate_metrics.png)

## Confusion matrices

Rows show actual class and columns show predicted class. Colors indicate the share of each actual class.

![Five-class confusion matrices](confusion_matrices.png)

[SVM–ANN counts](svm_ann_confusion_matrix.csv) · [XGBoost–XGBoost counts](xgboost_confusion_matrix.csv)

## Paired prediction comparison

| Outcome | Records |
| --- | ---: |
| Same final prediction | 20,170 |
| Different final prediction | 2,374 |
| Different Stage 1 decision | 2,239 |
| Both correct | 15,866 |
| Only SVM–ANN correct | 243 |
| Only XGBoost–XGBoost correct | 1,614 |
| Both incorrect | 4,821 |

[Aligned predictions for every test row](paired_predictions.csv) · [Crosstab of predicted classes](prediction_agreement_matrix.csv)

## Wall-clock time

| Measurement | Replicated SVM–ANN | XGBoost–XGBoost |
| --- | ---: | ---: |
| Stage 1 fit | 1,078.172 s | 0.929 s |
| Stage 2 fit | 1.478 s | 1.628 s |
| Total fit | 1,079.650 s | 2.556 s |
| Warm inference on full encoded holdout | 38.1854 s | 0.0214 s |

SVM–ANN fit durations come from its archived training metadata. The XGBoost durations exclude matrix construction and serialization. Fit timings are descriptive because the original runtime and implementations may differ. Inference is the median of 3 timed passes after one warm-up. Both stages and routing are included. Model loading, preprocessing, and file I/O are outside the timed region.

The SVM–ANN timing used the frozen models in memory in the same evaluation session and verified every prediction against the archive.

## Experiment scope

- **Hussain et al. (2016)** describe a binary SVM followed by a four-family ANN, using 41 inputs and their experimental subsets. [Published method and evaluation](https://www.atlantis-press.com/article/25868734.pdf)
- **Approximate SVM–ANN replication** uses the saved scikit-learn SVM, PyTorch ANN, expanded features, and the complete NSL-KDD partitions. [Frozen evaluation](../two_stage/metrics.json)
- **XGBoost NSL-KDD comparison** uses 150 binary rounds and 200 multiclass rounds with seed 42. The holdout was reserved for evaluation. Training used the original class distributions with unit weighting.
- **Existing research system** uses 120 features and 15 attack categories. The two boosting-round counts are the settings carried over from that system. The hyperparameters in this report describe the NSL-KDD experiment.

[Configuration and reproduction](../../xgboost_comparison/README.md) · [Training and reload metadata](../../models/xgboost_comparison/training_metadata.json) · [Full metrics and timing samples](metrics.json)
