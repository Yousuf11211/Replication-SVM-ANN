# 🧠 Replication-SVM-ANN — Two-Stage Intrusion Detection

> **A replication study on the NSL-KDD benchmark**
>
> Score the same network connections with an SVM–ANN cascade and a two-stage XGBoost classifier. Compare how the choice of model and feature encoding affects the attacks each system detects.

![Dataset](https://img.shields.io/badge/dataset-NSL--KDD-blue.svg)
![Python](https://img.shields.io/badge/research_Python-3.12-green.svg)
![Models](https://img.shields.io/badge/models-SVM%20%2B%20ANN-orange.svg)
![Holdout](https://img.shields.io/badge/test_rows-22%2C544-lightgrey.svg)

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Models and data](#-models-and-data)
- [Installation](#-installation)
- [Essential commands](#-essential-commands)
- [Usage](#-usage)
- [Evaluation results](#-evaluation-results)
- [Troubleshooting](#-troubleshooting)
- [Technology stack](#-technology-stack)
- [Educational value](#-educational-value)
- [Contributing](#-contributing)
- [License](#-license)
- [Disclaimer](#-disclaimer)
- [Acknowledgments](#-acknowledgments)
- [Contact and support](#-contact-and-support)
- [Additional resources](#-additional-resources)

---

## 🎯 Overview

This project implements the two-stage intrusion detector described by Hussain, Lalmuanawma, and Chhakchhuak. A binary classifier decides whether a connection is normal or suspicious. A second model assigns a family to each connection the first stage flags. The repository includes the raw NSL-KDD partitions, fitted preprocessors, trained models, and row-level predictions. [Replication notes](two_stage/README.md)

Start with the four-way report to compare the completed runs. To score new records, use the command-line predictor with the saved models. This is an independent benchmark with its own labels and input schema. [Four-way evaluation report](experiments/41_feature_xgboost/results/report.md)

---

## ✨ Features

- **Training-only preprocessing** fits numeric imputation, scaling, and categorical vocabularies on the training split.
- **Two feature representations** expose the same 41 source attributes as either 122 one-hot and numeric columns or 41 ordinal and numeric columns.
- **Paired comparisons** preserve test row order so each model's decision can be checked against the others on the same connection.
- **Artifact verification** checks model and preprocessing hashes and enforces encoded column order before scoring.

---

## 🏗️ Architecture

```text
41 raw NSL-KDD attributes
          ↓ fitted training transform
122-column baseline or 41-column ordinal representation
          ↓
Stage 1 · binary SVM or XGBoost
          ├─ Normal → final label: Normal
          └─ Attack → Stage 2 · ANN or XGBoost
                          └─ DoS / R2L / U2R / Probe
```

Both stages share the fitted representation. The predictor places family labels back into their original input positions, so normal and forwarded connections appear together in input order.

---

## 🧪 Models and Data

| Component | Implementation |
| --- | --- |
| Input | `KDDTrain+.txt` contains 125,973 tab-separated rows. `KDDTest+.txt` contains 22,544 comma-separated rows. Each carries 41 traffic attributes plus a label and difficulty field used for evaluation. |
| Stage 1 baseline | A scikit-learn RBF SVM trained on all training rows with `C=1.0` and `gamma=0.0001`. |
| Stage 2 baseline | A PyTorch network trained on 58,630 attack rows. It has one 35-unit tanh hidden layer, four output logits, and 180 epochs of Rprop. |
| XGBoost comparison | A binary booster trained for 150 rounds and a four-family booster trained for 200 rounds. The binary threshold is 0.5. |
| Family labels | Denial of service (DoS), remote to local (R2L), user to root (U2R), and Probe. |

The paper describes sampled subsets and 41 model inputs. The baseline here uses complete partitions, expands categorical attributes, and interprets the paper's hidden-layer setting as one layer of 35 units. The ordinal experiment measures what changes when both models receive 41 columns. [Preprocessing choices](preprocessing/README.md) · [ANN design](stage2/README.md)

---

## 🚀 Installation

1. **Clone the repository.** The saved tables, reports, and plots can be read immediately.

   ```bash
   git clone https://github.com/Yousuf11211/Replication-SVM-ANN.git
   cd Replication-SVM-ANN
   ```

2. **For prediction or training, create a Python 3.12 environment.** The following PowerShell commands install the preprocessing dependencies, plotting library, pinned CPU XGBoost, and the PyTorch version used for the archived ANN. [Dependency pins](xgboost_comparison/requirements.txt) · [ANN training environment](models/ann_multiclass_metadata.json)

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r xgboost_comparison/requirements.txt
   python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   ```

3. **Check the saved cascade.** Run from the repository root with that environment active. If a loader reports a Phase 1 hash mismatch, see Troubleshooting before regenerating anything.

   ```powershell
   python -m unittest two_stage.test_predict -v
   ```

---

## 🔧 Essential Commands

| Task | Command from the repository root |
| --- | --- |
| Score the supplied holdout using saved models | `python -m two_stage.predict KDDTest+.txt > raw_predictions.csv` |
| Score the same pre-encoded matrix | `python -m two_stage.predict --encoded data_processed/test.npz > encoded_predictions.csv` |
| Regenerate the baseline metrics, predictions, and confusion matrix | `python -m two_stage.evaluate` |
| Check archived preprocessing against the raw splits | `python -m preprocessing.validate` |
| Exercise the SVM fitting path on a 512-row sample | `python -m stage1.train --smoke-test` |

For a full refit, run these modules in order in a separate working copy. They write prepared arrays, models, and results to the standard project directories.

```powershell
python -m preprocessing.prepare
python -m preprocessing.validate
python -m stage1.train
python -m stage1.validate
python -m stage2.train
python -m stage2.validate
python -m two_stage.evaluate
```

---

## 💻 Usage

**Score raw traffic.** The CLI reads comma- or tab-separated rows. Headered inputs use the 41 names in the raw schema and can reorder columns. Headerless inputs must follow the original NSL-KDD field order and may include trailing label and difficulty fields. The CSV output contains the binary decision and final label for each row. [Raw schema](preprocessing/schema.json) · [Predictor guide](two_stage/README.md)

**Inspect the benchmark.** Open the paired predictions and filter for an actual attack whose first-stage decision was Normal. That row never reached the family model. Then look for a forwarded attack assigned to the wrong family. The two cases attribute errors to different stages. [Baseline predictions](results/two_stage/predictions.csv) · [Confusion matrix](results/two_stage/confusion_matrix.csv)

---

## 📊 Evaluation Results

All four rows summarize the same 22,544 held-out connections. Accuracy and macro F1 use the final five labels. Attack recall measures the share of true attacks forwarded by the binary gate. [Saved comparison](experiments/41_feature_xgboost/results/summary.csv)

| Model pair | Encoded inputs | Five-class accuracy | Macro F1 | Attack recall |
| --- | ---: | ---: | ---: | ---: |
| SVM–ANN | 122 one-hot | 71.46% | 0.4703 | 60.27% |
| SVM–ANN | 41 ordinal | 74.40% | 0.4834 | 59.46% |
| XGBoost–XGBoost | 122 one-hot | 77.54% | 0.5169 | 66.06% |
| XGBoost–XGBoost | 41 ordinal | 78.65% | 0.5392 | 68.07% |

With ordinal inputs, SVM–ANN five-class accuracy increased while attack recall fell. The baseline's gate returned Normal for 2,725 of 2,754 R2L connections and 194 of 200 U2R connections. The family classifier could only recover attacks that reached it. [Stage-level results](two_stage/README.md)

---

## 🔧 Troubleshooting

| Symptom | What to check |
| --- | --- |
| Phase 1 hash mismatch on a fresh clone | Compare file hashes with `preprocessing_artifacts` in the SVM metadata. In particular, the saved baseline expects CRLF line endings in `preprocessing/feature_names.json`. A checkout with LF in that file needs the original CRLF bytes. |
| Encoded column error | Use the exact ordered feature names for the selected representation. A 41-column ordinal matrix and a 41-field raw NSL-KDD row require different entry points. |
| Predictions change after preparing the data again | Load a preprocessor and both models from the same run. The refit workflow regenerates those artifacts as a set. |

See the recorded identities and the list of encoded names when diagnosing a load failure. [Model metadata](models/svm_binary_metadata.json) · [Baseline feature order](preprocessing/feature_names.json)

---

## 🛠️ Technology Stack

| Component | Tools |
| --- | --- |
| Preparation and storage | pandas, NumPy, SciPy, scikit-learn, joblib |
| SVM and ANN | scikit-learn SVC, PyTorch |
| Comparison and reporting | CPU XGBoost, Matplotlib, CSV and JSON reports |

---

## 📚 Educational Value

The study lets readers distinguish binary detection from attack-family classification, audit a train-only transform, and examine how a change in representation affects per-class recall. Each result is tied to the NSL-KDD holdout and the documented replication choices.

---

## 🤝 Contributing

For a model or preprocessing change, record the fitted schema, hyperparameters, package versions, and training partitions. Preserve row alignment in paired predictions and include gate metrics alongside the final five-class results. Run the cascade unit tests before submitting a change.

---

## 📄 License

The repository has no top-level license file. Confirm reuse terms for the code and NSL-KDD data separately.

---

## ⚠️ Disclaimer

The reported percentages describe the supplied NSL-KDD test partition. Assessing detection quality on current network traffic requires a separate evaluation.

---

## 🙏 Acknowledgments

The detector design follows Hussain, Lalmuanawma, and Chhakchhuak (2016). The preprocessing guide records the NSL-KDD source, the attack-family mapping references, and the implementation choices used here. [Study references](preprocessing/README.md)

---

## 📞 Contact and Support

For a reproduction question, include the model pair, encoding, failing command, and the relevant metadata file. [Email the maintainer](mailto:yousuffuddin2003@gmail.com)

---

## 📎 Additional Resources

- [Stage 1 SVM guide](stage1/README.md)
- [122-input XGBoost comparison](xgboost_comparison/README.md)
- [41-input SVM–ANN replication](experiments/41_feature_replication/README.md)
- [41-input XGBoost comparison](experiments/41_feature_xgboost/README.md)

---

<div align="center">

**Replication-SVM-ANN · NSL-KDD model comparison**

</div>
