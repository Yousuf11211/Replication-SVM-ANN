"""Run the frozen two-stage SVM–ANN classifier on raw or encoded NSL-KDD rows."""

import argparse
import csv
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from preprocessing.nsl_kdd import BINARY_CODES, FAMILY_CODES, FEATURES, METADATA, NUMERIC_FEATURES
from stage1.inference import BinarySVM
from stage2.inference import AttackANN

FAMILIES = tuple(sorted(FAMILY_CODES, key=FAMILY_CODES.__getitem__))
FINAL_CLASSES = ("Normal", *FAMILIES)


@dataclass(frozen=True)
class Predictions:
    """Positionally aligned gate codes and final labels."""

    stage1_codes: np.ndarray
    labels: np.ndarray


class TwoStageIDS:
    """Apply the saved Phase 1 transform and route SVM-positive rows to the ANN."""

    def __init__(self):
        self.svm = BinarySVM()
        self.ann = AttackANN()
        if (
            self.svm.feature_names != self.ann.feature_names
            or self.svm.metadata["preprocessing_artifacts"] != self.ann.metadata["preprocessing_artifacts"]
        ):
            raise ValueError("Saved models must use the same Phase 1 artifacts and encoded feature order.")
        self.feature_names = tuple(self.svm.feature_names)

    def predict_one(self, record: Mapping) -> str:
        """Return the final label for a single record keyed by the raw feature names."""
        return self.predict(pd.DataFrame([record])).labels[0]

    def predict(self, raw: pd.DataFrame) -> Predictions:
        """Score a batch of named raw features in input order."""
        if len(raw) == 0:
            return self.predict_encoded(np.empty((0, len(self.feature_names))))
        return self.predict_encoded(self.svm.encode(raw))

    def predict_encoded(self, encoded: pd.DataFrame | np.ndarray) -> Predictions:
        """Score named columns in exact order, or an array in the saved positional order."""
        if isinstance(encoded, pd.DataFrame):
            if tuple(encoded.columns) != self.feature_names:
                raise ValueError("Encoded columns must match the saved 122-column feature order.")
        else:
            values = np.asarray(encoded)
            shape = (len(self.feature_names),)
            if values.ndim != 2 or values.shape[1:] != shape:
                raise ValueError(f"Expected a two-dimensional encoded matrix with {shape[0]} columns.")
            encoded = pd.DataFrame(values, columns=self.feature_names, copy=False)

        labels = np.full(len(encoded), "Normal", dtype=object)
        if len(encoded) == 0:
            return Predictions(np.empty(0, dtype=np.int8), labels)

        gate = self.svm.predict_encoded(encoded)
        if gate.shape != (len(encoded),) or not np.isin(gate, list(BINARY_CODES.values())).all():
            raise RuntimeError("Unexpected binary predictions from Stage 1.")
        positions = np.flatnonzero(gate == BINARY_CODES["Attack"])
        if positions.size:
            codes = self.ann.predict_encoded(encoded.iloc[positions])
            if codes.shape != (positions.size,) or not np.isin(codes, list(FAMILY_CODES.values())).all():
                raise RuntimeError("Unexpected attack-family predictions from Stage 2.")
            names_by_code = {code: name for name, code in FAMILY_CODES.items()}
            labels[positions] = [names_by_code[code] for code in codes]
        return Predictions(gate, labels)


def read_traffic(path: Path) -> pd.DataFrame:
    """Parse raw comma- or tab-separated NSL-KDD, with or without a header."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        first_line = next((line for line in source if line.strip()), None)
        if first_line is None:
            return pd.DataFrame(columns=FEATURES)
        delimiter = "\t" if "\t" in first_line else ","
        reader = csv.reader(chain([first_line], source), delimiter=delimiter, strict=True)
        first = [field.strip() for field in next(reader)]
        if set(FEATURES).issubset(first):
            columns = first
            records = reader
        else:
            trailing = len(first) - len(FEATURES)
            if trailing not in range(len(METADATA) + 1):
                raise ValueError(f"{path.name}: expected 41 features with optional label and difficulty.")
            columns = FEATURES + METADATA[:trailing]
            records = chain([first], reader)
        if len(set(columns)) != len(columns):
            raise ValueError(f"{path.name}: column names must be unique.")
        positions = [columns.index(name) for name in FEATURES]
        rows = []
        for row in records:
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"{path.name}, record {reader.line_num}: expected {len(columns)} fields.")
            rows.append([row[i].strip() or np.nan for i in positions])
    frame = pd.DataFrame(rows, columns=FEATURES, dtype=object)
    for name in NUMERIC_FEATURES:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    return frame


def read_encoded(path: Path) -> pd.DataFrame | np.ndarray:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            return saved["X"]
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--encoded", action="store_true", help="Use encoded .npy, .npz, or named CSV input.")
    args = parser.parse_args()
    ids = TwoStageIDS()
    torch.set_num_threads(ids.ann.metadata["configuration"]["training"]["cpu_threads"])
    result = ids.predict_encoded(read_encoded(args.input)) if args.encoded else ids.predict(read_traffic(args.input))
    pd.DataFrame({"svm_prediction": result.stage1_codes, "final_prediction": result.labels}).to_csv(
        sys.stdout, index=False
    )


if __name__ == "__main__":
    main()
