# Controlled XGBoost–XGBoost comparison on NSL-KDD

This experiment compares the two model pairs using the existing 122-feature preprocessing output, label mappings, and complete NSL-KDD partitions. Stage 1 fits a binary model on the 125,973 rows in `data_processed/train.npz`. Stage 2 fits a four-family model on the 58,630 rows in `data_processed/ann_train.npz`. Training verifies that the saved attack-only archive exactly matches the attack rows of the binary archive, including row indices, features, and target values.

Each cascade evaluates all 22,544 `KDDTest+` rows in original order. Stage 1 returns Normal = 0 or Attack = 1. Binary XGBoost assigns Attack at `P(Attack) >= 0.5`. Stage 2 receives only those rows and chooses the largest of four family probabilities in code order DoS = 0, R2L = 1, U2R = 2, Probe = 3.

## Configuration

[config.json](config.json) fixes both stages before evaluation. The recipe uses XGBoost CPU histogram trees, four threads, seed 42, learning rate 0.1, depth 6, and 256 histogram bins. Stage 1 uses `binary:logistic` for 150 rounds. Stage 2 uses `multi:softprob` with one tree per family per round for 200 rounds. The config lists all explicit booster settings. The training metadata stores XGBoost's resolved configuration, including library defaults and learned intercept, plus input and model hashes, feature and target mappings, class counts, timings, package versions, and runtime details.

Each fit uses its full saved training partition and unit weighting. Row and column sampling rates are 1. Training uses a fixed number of rounds and an empty evaluation watchlist. The holdout is accessed by inference and evaluation after the fit. The selected hyperparameters belong to this experiment. The existing research system uses 120 features and 15 attack categories, and supplies only the 150 and 200 round counts used here.

Hussain et al. (2016) use a binary SVM followed by a four-family ANN with 41 inputs and their experimental subsets. The local replication approximates that method with scikit-learn and PyTorch on the complete partitions and expanded features. Its archived outputs supply the baseline for this comparison. [Published method and evaluation](https://www.atlantis-press.com/article/25868734.pdf) · [Local replication](../two_stage/README.md)

## Reproduce on Windows

Open PowerShell at `C:\Projects\Replication`. The commands add the pinned CPU wheel in a separate package directory and preserve the project Python environment. Use a new PowerShell window to keep the temporary `PYTHONPATH` scoped to this run.

```powershell
$py = '.\.venv\Scripts\python.exe'
$xgbPackages = Join-Path $env:TEMP ('replication-xgb-' + [guid]::NewGuid())
& $py -m pip install --no-deps --target $xgbPackages 'xgboost-cpu==3.4.1'
$env:PYTHONPATH = $xgbPackages
& $py -B -m xgboost_comparison.train
& $py -B -m xgboost_comparison.evaluate --benchmark-baseline
```

On the original Windows host, the pinned wheel was present in the local pip cache. If the install above cannot reach PyPI, substitute these commands for its `pip install` line while the cache entry is available.

```powershell
$cached = Join-Path $env:LOCALAPPDATA 'pip\Cache\http-v2\e\2\5\6\f\e256f46065c005783aaeebc0080a0aef60bc226ddf0ff0b9544b1005.body'
$wheel = Join-Path $env:TEMP 'xgboost_cpu-3.4.1-py3-none-win_amd64.whl'
Copy-Item $cached $wheel
& $py -m pip install --no-index --no-deps --target $xgbPackages $wheel
```

On Linux x86-64, use a Python 3.12 environment with [requirements.txt](requirements.txt) and run `python -B -m xgboost_comparison.train` followed by `python -B -m xgboost_comparison.evaluate`. The optional `--benchmark-baseline` flag requires the replication's PyTorch environment. It times the frozen SVM–ANN models in memory and checks every result against the archived predictions. The evaluator always uses the archived predictions for the paired comparison.

To run inference from the saved models in a separate process, reuse the same dependency environment and run from the project root.

```powershell
& $py -B -m xgboost_comparison.predict data_processed/test.npz
```

The inference CLI also accepts a `.npy` array or CSV with the encoded column names. Arrays must use the original positional order, and CSV headers must match it exactly. Pass the same matrix or DataFrame to `XGBoostCascade().predict_encoded(...)` for programmatic use. Training verifies that the saved and in-memory models return exactly the same probabilities on their respective training rows. Evaluation loads both saved models in a separate process and checks that repeated cascade predictions match row for row.

## Output files

| Path | Contents |
| --- | --- |
| `models/xgboost_comparison/binary.ubj` | Native binary XGBoost model. |
| `models/xgboost_comparison/multiclass.ubj` | Native four-class XGBoost model. |
| `models/xgboost_comparison/training_metadata.json` | Complete training and model provenance, timing, and reload verification. |
| `results/xgboost_comparison/report.md` | Side-by-side holdout results, class and gate metrics, timing, plots, and paired outcomes. |
| `results/xgboost_comparison/metrics.json` | Full-precision metrics, confusion counts, timing samples, and provenance for the comparison. |
| `results/xgboost_comparison/paired_predictions.csv` | Both cascades' Stage 1 decisions and final predictions alongside the original row IDs and true labels. |
| `results/xgboost_comparison/overall_metrics.csv` and `per_class_metrics.csv` | Tabular comparison with prediction counts and actual support. |
| `results/xgboost_comparison/*confusion_matrix.csv` and `confusion_matrices.png` | Individual five-class counts and side-by-side heatmaps. |
| `results/xgboost_comparison/class_and_gate_metrics.png` and `prediction_agreement_matrix.csv` | Class F1 and gate performance plots and the crosstab of the two cascades' predictions. |

Inference time is the median of three timed full-batch passes after one warm-up. It covers the two stages and routing on encoded features. Training times cover fitting, with the SVM and ANN durations read from their original model metadata.

[XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html) · [XGBoost model serialization](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html)
