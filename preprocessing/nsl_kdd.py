"""NSL-KDD input schema, target encoding, and train-fitted feature transforms."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CONFIG_DIR = Path(__file__).resolve().parent
ROOT = CONFIG_DIR.parent
OUTPUT_DIR = ROOT / "data_processed"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


SCHEMA = read_json(CONFIG_DIR / "schema.json")
LABELS = read_json(CONFIG_DIR / "label_mappings.json")
FEATURES = SCHEMA["features"]
CATEGORICAL_FEATURES = SCHEMA["categorical_features"]
NUMERIC_FEATURES = [name for name in FEATURES if name not in CATEGORICAL_FEATURES]
METADATA = SCHEMA["metadata"]
NORMAL_LABEL = LABELS["normal_label"]
BINARY_CODES = LABELS["binary_codes"]
FAMILY_CODES = LABELS["family_codes"]
ATTACK_TO_FAMILY = LABELS["attack_to_family"]
MISSING_CATEGORY = "__MISSING__"


def read_split(path, delimiter):
    columns = FEATURES + METADATA
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter=delimiter, strict=True)
        for row in reader:
            if len(row) != len(columns):
                raise ValueError(
                    f"{path.name}, line {reader.line_num}: expected {len(columns)} "
                    f"fields, found {len(row)} with delimiter {delimiter!r}"
                )
            rows.append([value.strip() or np.nan for value in row])
    frame = pd.DataFrame(rows, columns=columns, dtype=object)
    for name in NUMERIC_FEATURES + ["difficulty"]:
        try:
            numeric = pd.to_numeric(frame[name], errors="raise")
        except ValueError as error:
            raise ValueError(f"{path.name}, column {name}: {error}") from error
        if np.isinf(numeric).any():
            raise ValueError(f"{path.name}, column {name}: found infinity")
        frame[name] = numeric
    return frame


def load_datasets():
    datasets = {}
    for split, spec in SCHEMA["splits"].items():
        frame = read_split(ROOT / spec["file"], spec["delimiter"])
        if len(frame) != spec["rows"]:
            raise ValueError(f"{spec['file']}: expected {spec['rows']} rows, found {len(frame)}")
        datasets[split] = frame
    return datasets


def value_counts(series):
    return {str(value): int(count) for value, count in series.value_counts().sort_index().items()}


def unmapped_labels(frame):
    labels = frame["attack_label"]
    unknown = labels.notna() & labels.ne(NORMAL_LABEL) & ~labels.isin(ATTACK_TO_FAMILY)
    return value_counts(labels[unknown])


def require_known_labels(datasets):
    problems = {}
    for split, frame in datasets.items():
        unknown = unmapped_labels(frame)
        missing = int(frame["attack_label"].isna().sum())
        if unknown or missing:
            problems[split] = {"unmapped_attack_labels": unknown, "missing_attack_labels": missing}
    if problems:
        raise ValueError(f"Cannot encode attack labels. {json.dumps(problems)}")


def encode_targets(frame):
    require_known_labels({"dataset": frame})
    labels = frame["attack_label"]
    normal = labels.eq(NORMAL_LABEL)
    binary = np.where(normal, BINARY_CODES["Normal"], BINARY_CODES["Attack"])
    family = labels.map(ATTACK_TO_FAMILY).map(FAMILY_CODES)
    family = family.where(~normal, LABELS["normal_family_code"])
    return binary.astype(np.int8), family.to_numpy(dtype=np.int8)


def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value=MISSING_CATEGORY, keep_empty_features=True
        )),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC_FEATURES), ("categorical", categorical, CATEGORICAL_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
