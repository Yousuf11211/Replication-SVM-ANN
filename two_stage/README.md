# Two-stage SVM–ANN replication

`TwoStageIDS` uses the saved Stage 1 and Stage 2 loaders. Both loaders check their model and Phase 1 artifact hashes. The cascade verifies that they share the fitted preprocessor and ordered 122-column schema, then transforms a raw batch once. The SVM predicts a binary code for every row in the batch. Code `0` produces `Normal`. Code `1` sends the row to the ANN, which assigns DoS, R2L, U2R, or Probe. The final labels and SVM codes are returned in input order.

## Reproduce the evaluation

Run from the project root in the existing Python environment.

```powershell
.\.venv\Scripts\python.exe -B -m unittest two_stage.test_predict -v
.\.venv\Scripts\python.exe -B -m two_stage.evaluate
```

The evaluator transforms the original 22,544 `KDDTest+` rows and verifies exact agreement with the saved test feature matrix. It produces the cascade predictions before deriving the true classes for scoring. The standalone ANN diagnostic independently scores the 12,833 ground-truth attack rows. All three sets of metrics are saved under their own keys. The binary rates use Attack as the positive class. The five-class macro averages weight each class equally, and weighted F1 weights by actual class support.

All output paths are relative to the project root.

| Output | Contents |
| --- | --- |
| [metrics.json](../results/two_stage/metrics.json) | Separate Stage 1, standalone ANN, and cascade metrics, plus routing counts, model and Phase 1 SHA-256 identities, feature mapping, model configuration, and package versions. |
| [confusion_matrix.csv](../results/two_stage/confusion_matrix.csv) | Five-class counts with actual labels on rows and predicted labels on columns. |
| [confusion_matrix.png](../results/two_stage/confusion_matrix.png) | Annotated counts with color scaled to the share of each actual class. |
| [predictions.csv](../results/two_stage/predictions.csv) | All original test rows in order, with one-based row number, original attack label, actual class, SVM code, forwarding decision, and final prediction. |

## Run predictions

The raw command accepts comma- or tab-separated CSV/TXT. A header can supply raw columns in any order using their Phase 1 names. Headerless files use the original 41-feature order with optional trailing attack label and difficulty. The output includes the SVM code and final class.

```powershell
.\.venv\Scripts\python.exe -B -m two_stage.predict KDDTest+.txt > raw_predictions.csv
.\.venv\Scripts\python.exe -B -m two_stage.predict --encoded data_processed/test.npz > encoded_predictions.csv
```

Encoded inputs can be `.npy`, `.npz` with an `X` array, or comma-separated files with encoded column names in the exact [Phase 1 order](../preprocessing/feature_names.json). Arrays are positional and must already follow that order. Named encoded batches are checked against the saved column order.

```python
from two_stage.predict import TwoStageIDS

ids = TwoStageIDS()
label = ids.predict_one(raw_record)     # Mapping of raw feature names to values
raw_result = ids.predict(raw_frame)     # pandas DataFrame of named raw features
result = ids.predict_encoded(matrix)   # Ordered ndarray or an encoded DataFrame
print(result.stage1_codes, result.labels)
```

## Results and paper fidelity

The full cascade scored 71.46% five-class accuracy, 0.4703 macro F1, and 0.6702 weighted F1. The SVM returned 14,157 Normal decisions and forwarded 8,387 records. The final counts were 14,157 Normal, 6,337 DoS, 213 R2L, 11 U2R, and 1,826 Probe. The greatest losses were R2L and U2R, with the gate returning Normal for 2,725 of 2,754 R2L rows and 194 of 200 U2R rows.

Every correct five-class result requires a correct binary gate decision for that row. The evaluator checked this row by row. Of the 16,792 correct binary decisions, 683 attacks received the wrong family, leaving 16,109 correct five-class decisions. The binary attack detection rate was 60.27%, the false-positive rate was 6.72%, and the false-negative rate was 39.73%. The standalone ANN scored 73.79% accuracy and 0.5288 macro F1 on the true attacks.

Figure 2 and §5.2 of Hussain et al. describe passing SVM-positive traffic to a four-family ANN. The replication follows that routing. The paper describes experimental subsets and 41 model inputs. This evaluation uses the complete supplied holdout and the existing 122-column one-hot and scaled representation. The saved SVM uses scikit-learn's LIBSVM-backed RBF classifier with `gamma=0.0001` and assumed `C=1.0`. The saved PyTorch ANN uses one 35-unit tanh hidden layer as an approximation of the paper's under-specified hidden setting, with Rprop for 180 epochs. Table 9 reports results under the paper's experimental protocol. [Hussain et al. (2016)](https://www.atlantis-press.com/article/25868734.pdf)
