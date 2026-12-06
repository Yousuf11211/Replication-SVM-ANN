# NSL-KDD preprocessing

## Paper and replication choices

Hussain, Lalmuanawma, and Chhakchhuak (2016) use all 41 NSL-KDD inputs, a normal-versus-attack SVM, and an ANN trained on attack traffic to distinguish DoS, R2L, U2R, and Probe. Table 3 lists the 22 attack names used for the paper's family mapping. Sections 5.1–5.2 and Tables 4–5 describe the authors' experimental subsets and training roles. Section 6 describes 41-feature model inputs. [Paper PDF](https://www.atlantis-press.com/article/25868734.pdf)

This replication uses the complete supplied train and test partitions in their original order and yields 58,630 ANN training rows. The paper reports random experimental subsets, including 42,000 attack records for ANN training. The paper describes conversion to each classifier's input format and leaves the encoding, scaler, missing-value handling, and fitted statistics unspecified. The current encoding expands the 41 source inputs to 122 model columns. [Paper PDF](https://www.atlantis-press.com/article/25868734.pdf)

The ordered source feature names follow the machine-readable KDD schema, including `is_host_login` at position 21. The local training file uses tabs and the local test file uses commas. Both are headerless and end with the attack label and difficulty. [KDD feature schema](https://kdd.ics.uci.edu/databases/kddcup99/kddcup.names), [UNB NSL-KDD release description](https://www.unb.ca/cic/datasets/nsl.html)

The 22 training attack names follow the paper's groupings, with `guess_passwd` taken from the file spelling. The 17 test-only names follow Tang, Gu, and Wang's Table 1, including `httptunnel` as U2R and `worm` as R2L. This is a fixed target lookup. A missing attack label or any unmapped name stops preparation and validation with counts by split. [Hussain et al., Table 3](https://www.atlantis-press.com/article/25868734.pdf), [Tang et al., Table 1](https://www.mdpi.com/1424-8220/22/1/25)

## Feature and label transformations

- The 38 numeric fields use median imputation and standardization to zero training mean and unit training variance for nonconstant fields. Numeric indicator fields use the same branch. Constant fields retain their columns. An entirely missing training numeric field uses zero as its imputed value.
- `protocol_type`, `service`, and `flag` use full one-hot encoding. An unseen category produces zeros in that attribute's block. Missing categories use the reserved `__MISSING__` token, which follows the same unseen-value rule if absent during fitting.
- The train file alone fits the imputer, scaler, and category vocabulary. The same fitted transform serves both stages and the test split. Binary and family targets are generated separately from the model inputs.
- Binary labels use Normal = 0 and Attack = 1. Family codes use DoS = 0, R2L = 1, U2R = 2, and Probe = 3. The split archives use a family code of −1 for Normal. The ANN training archive contains only the four attack-family codes.

## Run from the project root

```powershell
.\.venv\Scripts\python.exe -B -m preprocessing.prepare
.\.venv\Scripts\python.exe -B -m preprocessing.validate
```

The existing Python 3.12 environment produced the saved artifacts. [requirements.txt](requirements.txt) records the library versions used. Validation reloads the fitted preprocessor, compares its learned numeric statistics and category vocabularies with the training file, and verifies the saved feature and target arrays against both original splits.

## Saved artifacts

| Path | Contents |
| --- | --- |
| `data_processed/train.npz` and `data_processed/test.npz` | `X` as a dense float64 matrix, `y_binary`, `y_family`, and separate `attack_label` and `difficulty` arrays for auditing. |
| `data_processed/ann_train.npz` | `X`, `y_family`, and zero-based `train_row_indices` into the original training order. |
| `data_processed/preprocessor.joblib` | Fitted scikit-learn transformer for a DataFrame with the named raw features. Pass numeric fields as numbers and represent missing values as NaN. |
| `preprocessing/feature_names.json` | Ordered names for the encoded columns in every `X` matrix. |
| `preprocessing/schema.json` and `preprocessing/label_mappings.json` | Ordered raw fields, file formats, and binary and attack-family definitions. |
| `data_processed/validation_report.json` | Shapes, class and family counts, missing values, unseen categories, held-out attack names, and unmapped labels. |
