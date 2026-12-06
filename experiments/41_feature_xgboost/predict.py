"""Reload the 41-input XGBoost cascade and predict on already encoded NSL-KDD rows."""

import argparse
from pathlib import Path
import sys

import pandas as pd

from preprocessing.nsl_kdd import LABELS, read_json
from xgboost_comparison.predict import XGBoostCascade, load_booster, read_encoded
from .common import METADATA_FILE, MODEL_FILES, MODELS, ORDINAL_METADATA, ordinal_preprocessing, verify_identity


class XGBoost41(XGBoostCascade):
    """Use the same two-stage decisions as the frozen run, with the separate 41-input models."""

    def __init__(self):
        self.metadata = read_json(MODELS / METADATA_FILE)
        preprocessing = ordinal_preprocessing()
        verify_identity(ORDINAL_METADATA, self.metadata["preprocessing_metadata"])
        configuration = self.metadata["configuration"]
        self.feature_names = preprocessing["feature_names"]
        self.threshold = configuration["binary_threshold"]
        if (
            self.metadata["feature_names"] != self.feature_names or configuration["feature_count"] != len(self.feature_names)
            or self.metadata["preprocessor"] != preprocessing["artifacts"]["preprocessor"]
            or self.metadata["label_mappings"] != LABELS or self.threshold != 0.5
        ):
            raise ValueError("The fitted models and saved preprocessing do not share the expected features or label mapping.")
        self.models = {}
        for stage, filename in MODEL_FILES.items():
            path = MODELS / filename
            verify_identity(path, self.metadata["stages"][stage]["model"])
            self.models[stage] = load_booster(path, self.feature_names, configuration, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Encoded .npz, .npy, or named .csv with 41 inputs.")
    result = XGBoost41().predict_encoded(read_encoded(parser.parse_args().input))
    pd.DataFrame({"xgboost_binary_prediction": result.stage1_codes, "final_prediction": result.labels}).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
