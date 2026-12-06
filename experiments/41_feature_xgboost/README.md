# 41-input XGBoost–XGBoost on NSL-KDD

This experiment reuses the verified ordinal model inputs and fitted transform from the [41-column SVM–ANN replication](../41_feature_replication/README.md). It fits a binary Normal/Attack model on the original 125,973 training rows and a four-family model on the original 58,630 training attacks. The evaluator uses all 22,544 original held-out rows in saved order.

Training copies the configuration from the [frozen 122-input XGBoost fit](../../models/xgboost_comparison/training_metadata.json) and replaces the feature count with 41. It uses `xgboost-cpu` 3.4.1, the same CPU histogram updater, four CPU threads, seed 42, 150 binary rounds, 200 family rounds, and a 0.5 attack threshold. The fit routines preserve the original class distributions without sample or class weights and use no evaluation watchlist or early stopping. The metadata saves the full explicit and resolved settings. The trainer checks both stages against the archived settings, with the input dimension updated and serialized fitted intercept and RNG state recorded separately. No preprocessing is refitted.

Stage 1 returns Normal = 0 or Attack = 1. Only rows with an Attack prediction are scored by Stage 2. The predicted family is the largest model probability in code order DoS, R2L, U2R, Probe. Training saves native UBJSON models and verifies exact probabilities before and after reload. A separate process loads the models for the holdout evaluation.

## Run in PowerShell

Run from `C:\Projects\Replication`. The first block locates the pinned package used in the previous run. If its DLL has been removed from the temporary directory, it installs the same version into a fresh directory. The original `.venv` is reused for its other packages.

```powershell
Set-Location 'C:\Projects\Replication'
$py = '.\.venv\Scripts\python.exe'
$reference = Get-Content 'models/xgboost_comparison/training_metadata.json' -Raw | ConvertFrom-Json
$xgbDll = $reference.xgboost_build.libxgboost
if (Test-Path -LiteralPath $xgbDll) {
    $xgbPackages = Split-Path (Split-Path (Split-Path $xgbDll))
} else {
    $xgbPackages = Join-Path $env:TEMP ('replication-xgb41-' + [guid]::NewGuid())
    & $py -m pip install --no-deps --target $xgbPackages 'xgboost-cpu==3.4.1'
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the pinned XGBoost CPU package.' }
}
$env:PYTHONPATH = $xgbPackages
& $py -B -m experiments.41_feature_xgboost.train
if ($LASTEXITCODE -ne 0) { throw 'The 41-input XGBoost fit failed.' }
& $py -B -m experiments.41_feature_xgboost.evaluate
```

The evaluator verifies every archived prediction from the 122-input SVM–ANN, 41-input SVM–ANN, and 122-input XGBoost cascades. It benchmarks the four loaded models on pre-encoded inputs in the same session. Each cascade gets one full-batch warm-up followed by three timed runs. The SVM inference passes can take several minutes. Original predictions and evaluations are read from their saved files.

To score an encoded batch using the saved 41-input XGBoost models, use the same dependency environment and run the following command.

```powershell
& $py -B -m experiments.41_feature_xgboost.predict experiments/41_feature_replication/data/test.npz
```

The loader accepts `.npz` with `X`, `.npy`, or a named CSV in the exact 41-column order. The existing 41-column transform can produce this input from raw data.

## Outputs

| Path | Contents |
| --- | --- |
| `models/binary.ubj`, `models/multiclass.ubj` | Native Stage 1 and Stage 2 models. |
| `models/training_metadata.json` | Full settings, input and model hashes, class distributions, fit times, and reload verification. |
| `results/report.md`, `results/summary.csv`, `results/metrics.json` | Four-way comparison, full metrics, and timing samples. |
| `results/per_class_recall.csv`, `results/confusion_*.csv`, `results/binary_confusion_*.csv` | Per-class recall and confusion counts. |
| `results/confusion_matrices.png`, `results/per_class_recall.png` | Side-by-side matrices and recall plot. |
| `results/paired_predictions.csv` | Original row IDs and the binary and final predictions from every cascade. |
| `results/contrasts.csv` | Algorithm comparisons within each representation, representation comparisons within each algorithm, and their interaction. |

The four-way comparison measures how changing both learners, from SVM–ANN to XGBoost–XGBoost, affects performance within each encoding. The representation comparison keeps the learner pair fixed and changes both categorical encoding and input width. The results describe the fixed NSL-KDD holdout under these configurations.
