"""Predict attack families from a headered CSV of named raw NSL-KDD features."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from preprocessing.nsl_kdd import FEATURES, LABELS, read_json
from .artifacts import CLASS_CODES, CLASS_NAMES, METADATA_PATH, MODEL_PATH, identity, load_preprocessor, phase1_identities
from .network import build_network


class AttackANN:
    """Load the saved ANN and its original Phase 1 feature transform."""

    def __init__(self):
        self.metadata = read_json(METADATA_PATH)
        if identity(MODEL_PATH) != self.metadata["model"]:
            raise ValueError("The ANN checkpoint does not match its metadata.")
        if phase1_identities() != self.metadata["preprocessing_artifacts"]:
            raise ValueError("Phase 1 artifacts differ from the ones used for ANN training.")
        self.preprocessor, self.feature_names = load_preprocessor()
        architecture = self.metadata["configuration"]["architecture"]
        if (
            self.metadata["training_status"] != "completed"
            or self.feature_names != self.metadata["feature_names"]
            or self.metadata["label_mappings"] != LABELS
            or architecture["input_features"] != len(self.feature_names)
            or architecture["output_classes"] != len(CLASS_CODES)
        ):
            raise ValueError("ANN configuration does not match the ordered Phase 1 features and family codes.")
        self.model = build_network(architecture)
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def encode(self, raw_features: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted preprocessor to a batch of named raw features."""
        if not raw_features.columns.is_unique:
            raise ValueError("Raw feature names must be unique.")
        missing = [name for name in FEATURES if name not in raw_features.columns]
        if missing:
            raise ValueError(f"Missing raw feature columns: {', '.join(missing)}")
        encoded = self.preprocessor.transform(raw_features.loc[:, FEATURES])
        return pd.DataFrame(encoded, index=raw_features.index, columns=self.feature_names, copy=False)

    @torch.inference_mode()
    def predict_encoded(self, encoded: pd.DataFrame) -> np.ndarray:
        """Return the family code for each row in an already encoded batch."""
        if encoded.columns.tolist() != self.feature_names:
            raise ValueError("Encoded columns must match the saved feature order.")
        features = np.ascontiguousarray(encoded.to_numpy(dtype=np.float32, copy=True))
        if not np.isfinite(features).all():
            raise ValueError("Encoded features must be finite in float32.")
        logits = self.model(torch.from_numpy(features))
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("ANN produced non-finite logits.")
        return logits.argmax(dim=1).numpy()

    def predict(self, raw_features: pd.DataFrame) -> np.ndarray:
        """Encode and predict a batch of raw attack rows."""
        return self.predict_encoded(self.encode(raw_features))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Headered CSV containing the 41 raw feature columns.")
    args = parser.parse_args()
    ann = AttackANN()
    torch.set_num_threads(ann.metadata["configuration"]["training"]["cpu_threads"])
    frame = pd.read_csv(args.input, keep_default_na=False, na_values=[""])
    codes = ann.predict(frame)
    pd.DataFrame({"family_code": codes, "family": np.asarray(CLASS_NAMES)[codes]}).to_csv(
        sys.stdout, index=False
    )


if __name__ == "__main__":
    main()
