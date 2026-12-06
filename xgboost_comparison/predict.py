"""Load the two saved XGBoost models and score encoded NSL-KDD rows in input order."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from preprocessing.nsl_kdd import BINARY_CODES, LABELS, read_json
from .artifacts import FAMILIES, METADATA_FILE, MODEL_FILES, MODELS_DIR, feature_names, identity


@dataclass(frozen=True)
class Predictions:
    stage1_codes: np.ndarray
    labels: np.ndarray


def predict_scores(model, X):
    return model.inplace_predict(X, strict_shape=True)


def load_booster(path, names, config, stage):
    threads = config["shared_parameters"]["nthread"]
    device = config["shared_parameters"]["device"]
    model = xgb.Booster(params={"nthread": threads, "device": device})
    model.load_model(path)
    model.set_param({"nthread": threads, "device": device})
    objective = json.loads(model.save_config())["learner"]["objective"]["name"]
    if (
        model.feature_names != names
        or model.num_features() != len(names)
        or model.num_boosted_rounds() != config[stage]["rounds"]
        or objective != config[stage]["parameters"]["objective"]
    ):
        raise ValueError(f"Unexpected feature order, round count, or objective in {path}.")
    return model


class XGBoostCascade:
    """Run the binary gate on every row and the family classifier on attack decisions."""

    def __init__(self):
        self.metadata = read_json(MODELS_DIR / METADATA_FILE)
        config = self.metadata["configuration"]
        self.feature_names = feature_names(config["feature_count"])
        self.threshold = config["binary_threshold"]
        if self.metadata["feature_names"] != self.feature_names or self.metadata["label_mappings"] != LABELS:
            raise ValueError("The models do not match the saved NSL-KDD feature and label mappings.")
        self.models = {}
        for stage, filename in MODEL_FILES.items():
            path = MODELS_DIR / filename
            if identity(path) != self.metadata["stages"][stage]["model"]:
                raise ValueError(f"Model artifact hash mismatch for {path}.")
            self.models[stage] = load_booster(path, self.feature_names, config, stage)

    def predict_encoded(self, encoded: pd.DataFrame | np.ndarray) -> Predictions:
        """Score named columns in saved order or a positional array in that same order."""
        if isinstance(encoded, pd.DataFrame) and list(encoded.columns) != self.feature_names:
            raise ValueError("Encoded columns must match the saved feature names and their ordering.")
        X = np.asarray(encoded)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected a two-dimensional matrix with {len(self.feature_names)} columns.")

        labels = np.full(len(X), "Normal", dtype=object)
        if not len(X):
            return Predictions(np.empty(0, dtype=np.int8), labels)

        attack_probability = predict_scores(self.models["binary"], X)
        if attack_probability.shape != (len(X), 1) or not np.isfinite(attack_probability).all():
            raise RuntimeError("Unexpected binary prediction scores.")
        forwarded = attack_probability[:, 0] >= self.threshold
        gate = np.where(forwarded, BINARY_CODES["Attack"], BINARY_CODES["Normal"]).astype(np.int8)
        if forwarded.any():
            family_scores = predict_scores(self.models["multiclass"], X[forwarded])
            if family_scores.shape != (int(forwarded.sum()), len(FAMILIES)) or not np.isfinite(family_scores).all():
                raise RuntimeError("Unexpected attack-family prediction scores.")
            labels[forwarded] = np.asarray(FAMILIES)[family_scores.argmax(axis=1)]
        return Predictions(gate, labels)


def read_encoded(path):
    extension = path.suffix.lower()
    if extension == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            return saved["X"]
    if extension == ".npy":
        return np.load(path, allow_pickle=False)
    if extension == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Expected .npz, .npy, or .csv encoded input, got {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="An encoded .npz, .npy, or named .csv file.")
    args = parser.parse_args()
    result = XGBoostCascade().predict_encoded(read_encoded(args.input))
    pd.DataFrame({
        "xgboost_binary_prediction": result.stage1_codes,
        "final_prediction": result.labels,
    }).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
