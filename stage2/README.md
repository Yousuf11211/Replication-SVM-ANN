# Stage 2 attack-family ANN

Stage 2 assigns an attack to DoS (`0`), R2L (`1`), U2R (`2`), or Probe (`3`). The saved Phase 1 preprocessor provides 122 ordered inputs. The ANN trains on all 58,630 rows in `data_processed/ann_train.npz` in their saved order. Validation selects the 12,833 ground-truth attack rows in the original held-out split.

## Paper and replication settings

Sections 5.2.2 and 6.2 describe a feedforward ANN trained with resilient backpropagation on four attack families. Section 6.2, Figure 8, and Table 8 associate the preferred 180-epoch run with a setting described as 35 hidden layers. The paper leaves the layer widths and connections unspecified. Figure 1 gives a generic example with one hidden layer. [Hussain et al. (2016)](https://www.atlantis-press.com/article/25868734.pdf)

This implementation approximates that setting with one 35-unit tanh hidden layer and four linear logits, for a `122 → 35 → 4` network with 4,449 trainable parameters. The width interpretation, tanh activation, Xavier uniform weights, zero biases, unweighted cross-entropy, and PyTorch optimizer settings are implementation choices. The paper reports a 42,000-record ANN training subset and 41 input features. This run uses the full supplied attack-only partition and the Phase 1 encoded representation. [Hussain et al., Table 5 and §6.2](https://www.atlantis-press.com/article/25868734.pdf)

The fit used PyTorch 2.15.0+cpu, float32, deterministic algorithms, four CPU threads, and initialization seed 42. Each of the 180 epochs made one full-batch Rprop update with an initial step of 0.01, step factors of 0.5 and 1.2, and step bounds of 0.000001 and 50. Each attack record contributed once per update with equal weight. The checkpoint holds the parameters after epoch 180. [PyTorch Rprop documentation](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Rprop.html)

## Run from the project root

```powershell
.\.venv\Scripts\python.exe -B -m stage2.train
.\.venv\Scripts\python.exe -B -m stage2.validate
```

The training command accepts `--config` with a JSON path. The configuration defines hidden widths and activations, initialization, Rprop settings, the epoch count, and the random seed. Inference uses the model configuration recorded when the checkpoint was produced. The metadata records the software versions and SHA-256 identities of the Phase 1 artifacts and the training array.

## Inference

Provide a headered CSV of attack rows with the 41 named raw feature columns from the Phase 1 schema. The command emits `family_code` and `family` for each row in the input order.

```powershell
.\.venv\Scripts\python.exe -B -m stage2.inference attacks.csv > attack_families.csv
```

```python
from stage2.inference import AttackANN

ann = AttackANN()
family_codes = ann.predict(raw_attack_rows)
```

The Python API also accepts already encoded batches through `predict_encoded` with the saved 122-column order. The loader verifies the checkpoint and Phase 1 artifact identities before applying the saved transformer and predicting.

## Completed run

The full fit completed in 1.478 seconds. Mean training loss went from 2.249941 before the first update to 0.000131 after epoch 180. The reloaded checkpoint achieved **73.79% accuracy** and **0.5288 macro F1** on the held-out attacks. Rows below are actual families and prediction columns show counts. Recall is the fraction correctly classified within each actual family.

| Actual | Predicted DoS | Predicted R2L | Predicted U2R | Predicted Probe | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| DoS | 6,671 | 367 | 20 | 400 | 89.45% |
| R2L | 658 | 1,035 | 367 | 694 | 37.58% |
| U2R | 0 | 37 | 41 | 122 | 20.50% |
| Probe | 540 | 100 | 58 | 1,723 | 71.17% |

The validator reproduced the saved holdout features from the original raw attack rows, checked batch predictions and feature order, and confirmed that inference produced valid family codes. The raw CSV command passed a separate check with reversed feature columns.

| Artifact | Contents |
| --- | --- |
| [config.json](config.json) | Configurable model and training settings. |
| [ann_multiclass.pth](../models/ann_multiclass.pth) | PyTorch model state dictionary. |
| [ann_multiclass_metadata.json](../models/ann_multiclass_metadata.json) | Saved configuration, labels, versions, input identities, and training results. |
| [ann_multiclass_validation.json](../models/ann_multiclass_validation.json) | Held-out confusion matrix, per-class metrics, and inference checks. |
