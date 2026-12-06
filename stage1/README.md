# Stage 1 binary SVM

Stage 1 predicts Normal (`0`) or Attack (`1`) from the 122 encoded columns produced by the fitted Phase 1 preprocessor. The fit uses all 125,973 rows of `data_processed/train.npz` in their saved order. Validation uses the 22,544 rows of `data_processed/test.npz` after the model is saved.

## Paper and replication settings

Hussain et al. used binary C-SVC with an RBF kernel and `gamma=0.0001` through MATLAB and LIBSVM 3.20. Sections 4.1 and 6.1 describe the classifier and kernel settings. Table 4 describes the paper's sampled experimental datasets, each with 41 model inputs. [Hussain et al. (2016)](https://www.atlantis-press.com/article/25868734.pdf)

This replication uses the LIBSVM implementation bundled with scikit-learn's `SVC`, the full supplied NSL-KDD partitions, and the saved Phase 1 one-hot encoding and scaling. `C=1.0` is an implementation assumption. The kernel cache is a runtime setting of 2,047 MiB, which fits the bundled LIBSVM byte-count conversion on Windows. The fit uses unweighted classes, default convergence tolerance, and disabled probability estimation. The full fit has no random seed. Seed 42 applies to the optional smoke sample. [scikit-learn SVC documentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [LIBSVM cache implementation](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/svm/src/libsvm/svm.cpp#L1363)

The held-out metrics describe this model and these partitions. The paper evaluated different experimental subsets and used a 41-column input representation.

## Run from the project root

```powershell
.\.venv\Scripts\python.exe -B -m stage1.train --smoke-test
.\.venv\Scripts\python.exe -B -u -m stage1.train
.\.venv\Scripts\python.exe -B -m stage1.validate
```

The smoke command fits 256 training rows per class and checks prediction shape and codes in memory. The full command saves only after a successful full fit. Validation reloads the model and preprocessor, checks that preprocessing the raw test file reproduces the saved test features exactly, and checks batch predictions and column ordering. It records a confusion matrix and metrics for the held-out split.

## Completed run

The smoke test passed on 512 training rows. The full 125,973-row fit converged in 1,078.172 seconds with 13,005 solver iterations and 20,128 support vectors. It used scikit-learn 1.9.1 on Windows. The initial full attempt was restarted after correcting the kernel cache size for this Windows build.

The model predicted 14,157 Normal and 8,387 Attack on the 22,544 held-out records. Batch inference took 42.301 seconds, and the raw CSV command passed a separate check with reordered input columns.

| Held-out metric | Result |
| --- | ---: |
| Accuracy | 74.49% |
| Balanced accuracy | 76.77% |
| Attack precision | 92.21% |
| Attack recall | 60.27% |
| Attack F1 | 72.89% |
| False positive rate | 6.72% |
| False negative rate | 39.73% |

## Inference

The command accepts a headered CSV containing the 41 raw feature names in the Phase 1 schema, with one row per connection. It emits a one-column CSV with a prediction per input row in the original row order.

```powershell
.\.venv\Scripts\python.exe -B -m stage1.inference connections.csv > predictions.csv
```

Python callers can load once and score multiple batches. Raw columns are selected by name. For an already encoded DataFrame, `predict_encoded` requires the exact saved column order.

```python
from stage1.inference import BinarySVM

svm = BinarySVM()
predictions = svm.predict(raw_connections)
```

## Files

| File | Contents |
| --- | --- |
| [config.json](config.json) | Fit parameters, expected split shapes, and smoke-test sample settings. |
| [svm_binary.joblib](../models/svm_binary.joblib) | Fitted scikit-learn `SVC`. |
| [svm_binary_metadata.json](../models/svm_binary_metadata.json) | Full fit details, class mapping, library versions, and SHA-256 identities for the model, training array, and Phase 1 artifacts. |
| [svm_binary_validation.json](../models/svm_binary_validation.json) | Held-out prediction counts, metrics, artifact identities, and verification checks. |
