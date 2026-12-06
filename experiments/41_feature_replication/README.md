# NSL-KDD SVM–ANN with 41 numerical inputs

This experiment tests whether a 41-column ordinal representation changes our approximate SVM–ANN replication. Both local runs use the full original `KDDTrain+` (125,973 rows) and `KDDTest+` (22,544 rows) in original order. Stage 2 trains on the same 58,630 attacks in both runs. The 122-column replication uses one-hot features, and its saved results supply the baseline.

Hussain et al. (2016) report average accuracies of 98.72% for SVM, 86% for ANN, and 99.95% for their hybrid system in Table 9. Their experimental subsets and MATLAB implementations differ from the local protocol. Section 5.1 describes format conversion and the use of all 41 NSL-KDD attributes. **The paper does not fully document categorical encoding.** Ordinal encoding and its scaling are choices for this experiment. [Published paper, sections 5–6 and Table 9](https://www.atlantis-press.com/article/25868734.pdf) · [Frozen 122-column replication](../../two_stage/README.md)

## Preprocessing

`prepare.py` reads the tab-separated training file and comma-separated test file, checks their pinned SHA-256 fingerprints, and fits the pipeline using training features only. The saved output follows the 41 attributes in `preprocessing/schema.json`. Attack label and difficulty are stored separately for auditing. The target codes are Normal = 0 and Attack = 1, and DoS = 0, R2L = 1, U2R = 2, Probe = 3 for Stage 2.

The 38 original numeric fields use train-median imputation and `StandardScaler` with the same recipe as the 122-column replication. The three categorical fields use the same missing-value token as Phase 1. `OrdinalEncoder` sorts observed training values and assigns one zero-based code per category. A previously unseen value receives code `-1` before standardization. A training-fitted `StandardScaler` standardizes the three code columns as well. The stored metadata records vocabularies, training means and scales for the ordinal columns, and the final values for unseen categories. Constant columns remain present. Ordinal codes introduce a category order and distances into the SVM and ANN inputs.

`validate.py` recalculates the fitted medians, vocabularies, and scaling statistics from training rows, probes the unseen-category path, verifies exact features after reloading the transformer, and compares every label, difficulty value, and attack-only row index with the frozen archives. It also checks that the 38 standardized numeric fields agree with the baseline within floating-point tolerance, all saved model inputs are finite, and both dataset hashes match the originals.

## Training and evaluation

- The binary model is scikit-learn `SVC` with RBF, `gamma=0.0001`, and `C=1.0`. The script uses the complete saved SVC configuration and checks all resolved parameters against the original fit. Metadata includes class counts, per-class and total support-vector counts, solver iterations, and fit time.
- The CPU ANN uses 41 inputs, 35 tanh hidden units, and 4 output logits. It uses PyTorch Rprop for 180 full-batch epochs, unweighted cross-entropy, float32 inputs, seed 42, and deterministic algorithms with four CPU threads. Xavier uniform initialization uses the existing tanh and output gains, with zero biases. Rprop uses the existing learning rate `0.01`, etas `(0.5, 1.2)`, step-size bounds `(1e-6, 50.0)`, and `foreach=False`. The ANN input width is the only change to the saved architecture and training configuration.
- Both fits read training arrays only. The new cascade sends only predicted attacks to the ANN. The standalone ANN diagnostic separately scores the 12,833 true attacks. The evaluator reloads the models, checks exact alignment and ground truth on all holdout rows, and tests the old models in memory against the original archived predictions. Its 122-column metrics come from the frozen archive.
- Each cascade receives one full encoded warm-up batch before three timed passes in the same evaluation session. Inference time is the median of those three passes, including both stages and routing. Model loading, preprocessing, and file I/O are outside the measured region. Fit times come from each run's training metadata.

## Reproduce on Windows

Run from `C:\Projects\Replication` using the same Python and package versions that produced the baseline. The existing `.venv` already has the required libraries. Training the RBF SVM and timing repeated holdout passes can take several minutes.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m experiments.41_feature_replication.prepare
& $py -B -m experiments.41_feature_replication.validate
& $py -B -m experiments.41_feature_replication.train
& $py -B -m experiments.41_feature_replication.evaluate
```

Pass `svm` or `ann` to `train` to fit one of the new models independently. To use the saved pipeline for inference, pass raw standard NSL-KDD input or an already encoded matrix.

```powershell
& $py -B -m experiments.41_feature_replication.predict KDDTest+.txt
& $py -B -m experiments.41_feature_replication.predict --encoded experiments/41_feature_replication/data/test.npz
```

Raw input can be a comma- or tab-delimited file in standard feature order, or it can supply a header with the raw feature names. Encoded inputs can be an `.npz` with `X`, an `.npy` array, or a CSV with the ordered feature names.

## Outputs

| Path in this experiment | Contents |
| --- | --- |
| `data/preprocessor_41.joblib` | Fitted ordered 41-input transform. |
| `data/train.npz`, `data/test.npz`, `data/ann_train.npz` | Full split arrays and exact attack-only training slice. |
| `data/preprocessing_metadata.json`, `data/validation.json` | Feature order, mappings, provenance, and validation evidence. |
| `models/svm_binary_41.joblib`, `models/ann_multiclass_41.pth` | Fitted SVC and ANN weights. |
| `models/*_metadata.json` | Training settings, artifact hashes, fit timings, and support counts. |
| `results/report.md`, `results/comparison.csv`, `results/metrics.json` | Side-by-side report, summary scores, and detailed metrics. |
| `results/per_class.csv`, `results/paired_predictions.csv` | Per-class results, predictions, and Stage 1 misses. |
| `results/confusion_*.csv`, `results/confusion_matrices.png`, `results/performance_comparison.png` | Count tables and side-by-side figures for the two representations. |
