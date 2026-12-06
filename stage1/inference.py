"""Predict Normal (0) or Attack (1) from a CSV of named NSL-KDD features."""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC

from preprocessing.nsl_kdd import BINARY_CODES, FEATURES, read_json
from .artifacts import METADATA_PATH, MODEL_PATH, identity, load_preprocessor, phase1_identity


class BinarySVM:
    """Load the fitted Stage 1 model and its original Phase 1 feature transform."""

    def __init__(self):
        self.metadata = read_json(METADATA_PATH)
        if identity(MODEL_PATH) != self.metadata["model"]:
            raise ValueError("The saved model does not match its training metadata.")
        if phase1_identity() != self.metadata["preprocessing_artifacts"]:
            raise ValueError("The Phase 1 artifacts differ from those used for Stage 1 training.")
        self.model = joblib.load(MODEL_PATH)
        self.preprocessor, self.feature_names = load_preprocessor()
        if (
            not isinstance(self.model, SVC)
            or self.model.fit_status_ != 0
            or self.model.n_features_in_ != len(self.feature_names)
            or self.model.n_features_in_ != self.metadata["input_features"]
            or self.model.feature_names_in_.tolist() != self.feature_names
            or self.model.classes_.tolist() != sorted(BINARY_CODES.values())
            or self.metadata["class_mapping"] != BINARY_CODES
        ):
            raise ValueError("The trained SVC does not match the expected feature order or binary classes.")

    def encode(self, raw_features: pd.DataFrame) -> pd.DataFrame:
        """Apply the saved preprocessor to named raw feature columns."""
        if not raw_features.columns.is_unique:
            raise ValueError("Input column names must be unique.")
        missing = [name for name in FEATURES if name not in raw_features.columns]
        if missing:
            raise ValueError(f"Missing raw feature columns: {', '.join(missing)}")
        encoded = self.preprocessor.transform(raw_features.loc[:, FEATURES])
        return pd.DataFrame(encoded, columns=self.feature_names, index=raw_features.index, copy=False)

    def predict_encoded(self, encoded: pd.DataFrame) -> np.ndarray:
        """Predict a batch already encoded in the stored feature order."""
        if encoded.columns.tolist() != self.feature_names:
            raise ValueError("Encoded input columns must match the stored feature order.")
        return self.model.predict(encoded)

    def predict(self, raw_features: pd.DataFrame) -> np.ndarray:
        """Encode and predict a batch of raw rows."""
        return self.predict_encoded(self.encode(raw_features))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Headered CSV with the 41 raw feature columns.")
    args = parser.parse_args()
    model = BinarySVM()
    frame = pd.read_csv(args.input, keep_default_na=False, na_values=[""])
    predictions = model.predict(frame)
    pd.DataFrame({"prediction": predictions}).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
