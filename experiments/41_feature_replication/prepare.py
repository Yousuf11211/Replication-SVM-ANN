"""Fit and persist the 41-column training-only NSL-KDD transform and arrays."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from preprocessing.nsl_kdd import (
    BINARY_CODES, CATEGORICAL_FEATURES, FAMILY_CODES, FEATURES, LABELS, MISSING_CATEGORY, NUMERIC_FEATURES,
    OUTPUT_DIR, ROOT, encode_targets, load_datasets, write_json,
)
from .common import (
    ATTACK_TRAIN_RECORDS, DATA, PREPROCESSING_METADATA, PREPROCESSOR, class_counts,
    environment, identity, raw_identities,
)

UNKNOWN_CODE = -1


def make_transform():
    if len(FEATURES) != 41 or len(NUMERIC_FEATURES) != 38 or FEATURES[1:4] != CATEGORICAL_FEATURES:
        raise ValueError("Unexpected NSL-KDD feature layout.")
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY, keep_empty_features=True)),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=UNKNOWN_CODE, dtype=np.float64)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("duration", numeric, FEATURES[:1]),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("numeric", numeric, FEATURES[4:]),
    ], remainder="drop", verbose_feature_names_out=False)


def split_arrays(frame, processor):
    matrix = processor.transform(frame.loc[:, FEATURES])
    if matrix.shape != (len(frame), len(FEATURES)) or not np.isfinite(matrix).all():
        raise ValueError("The transform must produce exactly 41 finite values per row.")
    binary, family = encode_targets(frame)
    return {
        "X": matrix, "y_binary": binary, "y_family": family,
        "attack_label": frame["attack_label"].to_numpy(dtype=str),
        "difficulty": frame["difficulty"].to_numpy(),
    }


def categorical_audit(processor, datasets):
    branch = processor.named_transformers_["categorical"]
    encoder, scaler = branch.named_steps["ordinal"], branch.named_steps["scale"]
    metadata = {}
    for i, name in enumerate(CATEGORICAL_FEATURES):
        vocabulary = encoder.categories_[i].tolist()
        test = datasets["test"][name].fillna(MISSING_CATEGORY)
        unknown = test[~test.isin(vocabulary)].value_counts().sort_index()
        metadata[name] = {
            "training_vocabulary_in_code_order": vocabulary,
            "test_unseen_counts": {key: int(count) for key, count in unknown.items()},
            "training_ordinal_mean": float(scaler.mean_[i]),
            "training_ordinal_scale": float(scaler.scale_[i]),
            "standardized_unknown_value": float((UNKNOWN_CODE - scaler.mean_[i]) / scaler.scale_[i]),
        }
    return metadata


def main():
    raw = raw_identities()
    datasets = load_datasets()
    processor = make_transform().fit(datasets["train"].loc[:, FEATURES])
    if processor.get_feature_names_out().tolist() != FEATURES:
        raise ValueError("The fitted transform changed original feature order.")
    metadata = {
        "feature_names": FEATURES,
        "label_mappings": LABELS,
        "raw_sources": raw,
        "fit_partition": "train",
        "fit_records": len(datasets["train"]),
        "numeric_transform": "Median imputation and StandardScaler fitted on the training numerical features",
        "categorical_transform": "Training-only OrdinalEncoder followed by a training-only StandardScaler on the codes",
        "unknown_ordinal_code_before_standardization": UNKNOWN_CODE,
        "missing_category_token": MISSING_CATEGORY,
        "categorical_columns": categorical_audit(processor, datasets),
        "splits": {},
        "environment": environment("numpy", "pandas", "scikit-learn", "scipy", "joblib"),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA) as temporary:
        staging = Path(temporary)
        for split, frame in datasets.items():
            arrays = split_arrays(frame, processor)
            with np.load(OUTPUT_DIR / f"{split}.npz", allow_pickle=False) as baseline:
                for label in ("y_binary", "y_family", "attack_label", "difficulty"):
                    np.testing.assert_array_equal(arrays[label], baseline[label], strict=True)
            np.savez_compressed(staging / f"{split}.npz", **arrays)
            metadata["splits"][split] = {
                "shape": list(arrays["X"].shape), "dtype": str(arrays["X"].dtype),
                "binary_counts": class_counts(arrays["y_binary"], BINARY_CODES),
                "family_counts": class_counts(arrays["y_family"], FAMILY_CODES),
            }
            if split == "train":
                rows = np.flatnonzero(arrays["y_binary"] == BINARY_CODES["Attack"])
                if len(rows) != ATTACK_TRAIN_RECORDS:
                    raise ValueError("Unexpected attack training count.")
                np.savez_compressed(staging / "ann_train.npz", X=arrays["X"][rows],
                                    y_family=arrays["y_family"][rows], train_row_indices=rows)
        joblib.dump(processor, staging / PREPROCESSOR.name, compress=3)
        if raw_identities() != raw:
            raise RuntimeError("Raw datasets changed during preprocessing.")
        names = {"train": "train.npz", "test": "test.npz", "ann_train": "ann_train.npz", "preprocessor": PREPROCESSOR.name}
        metadata["artifacts"] = {
            name: identity(staging / filename) | {"path": (DATA / filename).relative_to(ROOT).as_posix()}
            for name, filename in names.items()
        }
        write_json(staging / PREPROCESSING_METADATA.name, metadata)
        for filename in (*names.values(), PREPROCESSING_METADATA.name):
            (staging / filename).replace(DATA / filename)
    print("Saved 41-column train, test, attack-only train and fitted preprocessor.", flush=True)


if __name__ == "__main__":
    main()
