"""Validate saved preprocessing artifacts against the original NSL-KDD files."""

import json

import joblib
import numpy as np

from .nsl_kdd import (
    ATTACK_TO_FAMILY,
    BINARY_CODES,
    CATEGORICAL_FEATURES,
    CONFIG_DIR,
    FAMILY_CODES,
    FEATURES,
    MISSING_CATEGORY,
    NORMAL_LABEL,
    NUMERIC_FEATURES,
    OUTPUT_DIR,
    encode_targets,
    load_datasets,
    read_json,
    require_known_labels,
    unmapped_labels,
    value_counts,
    write_json,
)


def check_fitted_state(preprocessor, train):
    np.testing.assert_array_equal(preprocessor.feature_names_in_, FEATURES)
    numeric = preprocessor.named_transformers_["numeric"]
    numeric_train = train[NUMERIC_FEATURES]
    medians = numeric_train.median().fillna(0)
    np.testing.assert_array_equal(numeric["imputer"].statistics_, medians)
    imputed_train = numeric_train.fillna(medians).to_numpy(dtype=np.float64)
    np.testing.assert_allclose(numeric["scaler"].mean_, imputed_train.mean(axis=0))
    np.testing.assert_allclose(numeric["scaler"].var_, imputed_train.var(axis=0))

    categorical = preprocessor.named_transformers_["categorical"]
    encoder = categorical["one_hot"]
    for name, categories in zip(CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        expected = sorted(train[name].fillna(MISSING_CATEGORY).unique())
        np.testing.assert_array_equal(categories, expected)
    return dict(zip(CATEGORICAL_FEATURES, encoder.categories_, strict=True))


def split_report(frame, matrix, binary, family, vocabulary):
    missing = frame.isna().sum()
    unseen = {}
    for name, categories in vocabulary.items():
        values = frame[name]
        unseen[name] = value_counts(values[values.notna() & ~values.isin(categories)])
    return {
        "raw_shape": list(frame.shape),
        "source_feature_shape": [len(frame), len(FEATURES)],
        "encoded_shape": list(matrix.shape),
        "binary_distribution": {
            name: int(np.count_nonzero(binary == code)) for name, code in BINARY_CODES.items()
        },
        "attack_family_distribution": {
            name: int(np.count_nonzero(family == code)) for name, code in FAMILY_CODES.items()
        },
        "missing_values": {
            "total": int(missing.sum()),
            "by_column": {name: int(count) for name, count in missing.items() if count},
        },
        "unknown_categorical_values": unseen,
        "unmapped_attack_labels": unmapped_labels(frame),
    }


def main():
    datasets = load_datasets()
    require_known_labels(datasets)
    preprocessor = joblib.load(OUTPUT_DIR / "preprocessor.joblib")
    feature_names = read_json(CONFIG_DIR / "feature_names.json")
    np.testing.assert_array_equal(feature_names, preprocessor.get_feature_names_out())
    vocabulary = check_fitted_state(preprocessor, datasets["train"])
    test_only = datasets["test"]["attack_label"]
    test_only = test_only[test_only.ne(NORMAL_LABEL) & ~test_only.isin(datasets["train"]["attack_label"])]
    report = {
        "encoded_feature_count": len(feature_names),
        "source_numeric_feature_count": len(NUMERIC_FEATURES),
        "training_category_counts": {name: len(values) for name, values in vocabulary.items()},
        "test_only_attack_types": {
            name: {"family": ATTACK_TO_FAMILY[name], "test_rows": count}
            for name, count in value_counts(test_only).items()
        },
    }

    for split, frame in datasets.items():
        binary, family = encode_targets(frame)
        with np.load(OUTPUT_DIR / f"{split}.npz") as saved:
            matrix = saved["X"]
            np.testing.assert_equal(matrix.shape, (len(frame), len(feature_names)))
            np.testing.assert_equal(np.isfinite(matrix).all(), True)
            np.testing.assert_array_equal(matrix, preprocessor.transform(frame[FEATURES]))
            np.testing.assert_array_equal(saved["y_binary"], binary)
            np.testing.assert_array_equal(saved["y_family"], family)
            np.testing.assert_array_equal(saved["attack_label"], frame["attack_label"].to_numpy(dtype=str))
            np.testing.assert_array_equal(saved["difficulty"], frame["difficulty"].to_numpy())
        report[split] = split_report(frame, matrix, binary, family, vocabulary)

        if split == "train":
            attack_rows = np.flatnonzero(binary == BINARY_CODES["Attack"])
            with np.load(OUTPUT_DIR / "ann_train.npz") as ann:
                np.testing.assert_array_equal(ann["train_row_indices"], attack_rows)
                np.testing.assert_array_equal(ann["X"], matrix[attack_rows])
                np.testing.assert_array_equal(ann["y_family"], family[attack_rows])
            report["ann_train"] = {
                "encoded_shape": [len(attack_rows), len(feature_names)],
                "attack_family_distribution": report["train"]["attack_family_distribution"],
            }

    write_json(OUTPUT_DIR / "validation_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, AssertionError) as error:
        raise SystemExit(str(error)) from error
