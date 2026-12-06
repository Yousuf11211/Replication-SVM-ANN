"""Load the new 41-feature artifacts and run the SVM–ANN cascade in input order."""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.svm import SVC

from preprocessing.nsl_kdd import BINARY_CODES, FEATURES, LABELS, read_json
from stage2.network import build_network
from two_stage.predict import Predictions, read_encoded, read_traffic
from .common import (
    ANN_METADATA, ANN_MODEL, FAMILIES, PREPROCESSOR, SVM_METADATA, SVM_MODEL, preprocessing_metadata, verify_identity,
)


class SVMANN41:
    """Use the saved ordinal transform and send SVM positives to the 41-input ANN."""

    def __init__(self):
        self.preprocessing = preprocessing_metadata()
        self.feature_names = self.preprocessing["feature_names"]
        self.svm_metadata = read_json(SVM_METADATA)
        self.ann_metadata = read_json(ANN_METADATA)
        artifacts = self.preprocessing["artifacts"]
        verify_identity(PREPROCESSOR, artifacts["preprocessor"])
        for stage, model, split in (
            (self.svm_metadata, SVM_MODEL, "train"), (self.ann_metadata, ANN_MODEL, "ann_train"),
        ):
            verify_identity(model, stage["model"])
            if (
                stage["training_status"] != "completed" or stage["preprocessor"] != artifacts["preprocessor"]
                or stage["training_array"] != artifacts[split] or stage["label_mappings"] != LABELS
                or stage["feature_names"] != self.feature_names
            ):
                raise ValueError(f"Incompatible training, feature, or label provenance for {model}.")
        self.processor = joblib.load(PREPROCESSOR)
        if self.processor.get_feature_names_out().tolist() != self.feature_names:
            raise ValueError("The saved preprocessor outputs an incompatible feature order.")
        self.svm = joblib.load(SVM_MODEL)
        if (
            not isinstance(self.svm, SVC) or self.svm.fit_status_ != 0
            or self.svm.feature_names_in_.tolist() != self.feature_names
            or self.svm.classes_.tolist() != sorted(BINARY_CODES.values())
            or len(self.svm.support_) != self.svm_metadata["support_vectors"]
        ):
            raise ValueError("The 41-column SVM has incompatible features, classes, or support vectors.")
        architecture = self.ann_metadata["configuration"]["architecture"]
        if architecture["input_features"] != len(self.feature_names) or architecture["output_classes"] != len(FAMILIES):
            raise ValueError("The ANN architecture does not match the feature and label dimensions.")
        self.ann = build_network(architecture)
        self.ann.load_state_dict(torch.load(ANN_MODEL, map_location="cpu", weights_only=True), strict=True)
        self.ann.eval()

    def encode(self, raw: pd.DataFrame) -> pd.DataFrame:
        if not raw.columns.is_unique or not set(FEATURES).issubset(raw.columns):
            raise ValueError("Raw input requires each of the 41 standard feature names exactly once.")
        if raw.empty:
            return pd.DataFrame(index=raw.index, columns=self.feature_names, dtype=np.float64)
        values = self.processor.transform(raw.loc[:, FEATURES])
        return pd.DataFrame(values, columns=self.feature_names, index=raw.index, copy=False)

    @torch.inference_mode()
    def predict_attack_families(self, encoded: pd.DataFrame) -> np.ndarray:
        """Return family codes for encoded rows sent to the attack-family classifier."""
        if encoded.columns.tolist() != self.feature_names:
            raise ValueError("ANN input must follow the stored 41-column order.")
        features = np.ascontiguousarray(encoded.to_numpy(dtype=np.float32, copy=True))
        if not np.isfinite(features).all():
            raise ValueError("ANN input must contain finite values in float32.")
        logits = self.ann(torch.from_numpy(features))
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("ANN produced non-finite logits.")
        return logits.argmax(dim=1).numpy()

    def predict_encoded(self, encoded: pd.DataFrame | np.ndarray) -> Predictions:
        if isinstance(encoded, pd.DataFrame):
            if encoded.columns.tolist() != self.feature_names:
                raise ValueError("Encoded columns must follow the stored 41-column order.")
        else:
            values = np.asarray(encoded)
            if values.ndim != 2 or values.shape[1] != len(self.feature_names):
                raise ValueError("Expected a two-dimensional matrix with 41 ordered columns.")
            encoded = pd.DataFrame(values, columns=self.feature_names, copy=False)
        labels = np.full(len(encoded), "Normal", dtype=object)
        if encoded.empty:
            return Predictions(np.empty(0, dtype=np.int8), labels)

        gate = self.svm.predict(encoded)
        if gate.shape != (len(encoded),) or not np.isin(gate, list(BINARY_CODES.values())).all():
            raise RuntimeError("Unexpected binary predictions from the 41-column SVM.")
        positions = np.flatnonzero(gate == BINARY_CODES["Attack"])
        if positions.size:
            codes = self.predict_attack_families(encoded.iloc[positions])
            labels[positions] = np.asarray(FAMILIES)[codes]
        return Predictions(gate, labels)

    def predict(self, raw: pd.DataFrame) -> Predictions:
        return self.predict_encoded(self.encode(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--encoded", action="store_true", help="Read encoded .npy, .npz, or named CSV input.")
    args = parser.parse_args()
    model = SVMANN41()
    torch.set_num_threads(model.ann_metadata["configuration"]["training"]["cpu_threads"])
    result = model.predict_encoded(read_encoded(args.input)) if args.encoded else model.predict(read_traffic(args.input))
    pd.DataFrame({"svm_prediction_41": result.stage1_codes, "final_prediction_41": result.labels}).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
