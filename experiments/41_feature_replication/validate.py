"""Validate original inputs, fitted train-only statistics, and saved 41-column archives."""

import joblib
import numpy as np

from preprocessing.nsl_kdd import (
    BINARY_CODES, CATEGORICAL_FEATURES, CONFIG_DIR, FEATURES, MISSING_CATEGORY, NUMERIC_FEATURES, OUTPUT_DIR,
    load_datasets, read_json, write_json,
)
from .common import DATA, PREPROCESSOR, preprocessing_metadata, raw_identities, read_array, verify_identity, verify_split_labels
from .prepare import UNKNOWN_CODE, categorical_audit, split_arrays


def verify_scale(scaler, train):
    if scaler.n_samples_seen_ != len(train):
        raise ValueError("Scaler fitted row count differs from the training partition.")
    np.testing.assert_allclose(scaler.mean_, train.mean(axis=0), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(scaler.var_, train.var(axis=0), rtol=1e-10, atol=1e-12)


def verify_fitted_parameters(processor, datasets, metadata):
    train = datasets["train"]
    if processor.feature_names_in_.tolist() != FEATURES or processor.get_feature_names_out().tolist() != FEATURES:
        raise ValueError("Raw and transformed feature names must match the original order.")
    for name, columns in (("duration", FEATURES[:1]), ("numeric", FEATURES[4:])):
        branch = processor.named_transformers_[name]
        values = train.loc[:, columns].to_numpy(dtype=np.float64)
        all_missing = np.isnan(values).all(axis=0)
        medians = np.zeros(values.shape[1])
        medians[~all_missing] = np.nanmedian(values[:, ~all_missing], axis=0)
        np.testing.assert_array_equal(branch.named_steps["impute"].statistics_, medians)
        verify_scale(branch.named_steps["scale"], np.where(np.isnan(values), medians, values))

    branch = processor.named_transformers_["categorical"]
    encoder = branch.named_steps["ordinal"]
    if encoder.handle_unknown != "use_encoded_value" or encoder.unknown_value != UNKNOWN_CODE:
        raise ValueError("Unexpected handling for unseen categories.")
    train_codes = []
    probe = train.loc[:, FEATURES].iloc[[0]].copy()
    for index, column in enumerate(CATEGORICAL_FEATURES):
        category = train[column].fillna(MISSING_CATEGORY)
        vocabulary = sorted(category.unique())
        np.testing.assert_array_equal(encoder.categories_[index], vocabulary)
        train_codes.append(category.map(dict(zip(vocabulary, range(len(vocabulary))))).to_numpy(dtype=np.float64))
        unseen = "__UNSEEN_VALIDATION_CATEGORY__"
        if unseen in vocabulary:
            raise ValueError("Validation marker unexpectedly present in the training vocabulary.")
        probe[column] = unseen
    verify_scale(branch.named_steps["scale"], np.column_stack(train_codes))
    if categorical_audit(processor, datasets) != metadata["categorical_columns"]:
        raise ValueError("Recorded vocabulary, scaling or held-out unknown category counts differ.")
    unknown_values = [metadata["categorical_columns"][name]["standardized_unknown_value"] for name in CATEGORICAL_FEATURES]
    np.testing.assert_allclose(processor.transform(probe)[0, 1:4], unknown_values)


def main():
    metadata = preprocessing_metadata()
    raw = raw_identities()
    datasets = load_datasets()
    if raw != metadata["raw_sources"] or metadata["fit_partition"] != "train" or metadata["fit_records"] != len(datasets["train"]):
        raise ValueError("Unexpected preprocessing fit provenance.")
    verify_identity(PREPROCESSOR, metadata["artifacts"]["preprocessor"])
    processor = joblib.load(PREPROCESSOR)
    verify_fitted_parameters(processor, datasets, metadata)
    baseline_names = read_json(CONFIG_DIR / "feature_names.json")
    baseline_numeric = [baseline_names.index(name) for name in NUMERIC_FEATURES]
    ordinal_numeric = [FEATURES.index(name) for name in NUMERIC_FEATURES]
    for split, frame in datasets.items():
        arrays = read_array(split, metadata)
        verify_split_labels(arrays)
        for key, expected in split_arrays(frame, processor).items():
            np.testing.assert_array_equal(arrays[key], expected, strict=True)
        with np.load(OUTPUT_DIR / f"{split}.npz", allow_pickle=False) as baseline:
            for key in ("y_binary", "y_family", "attack_label", "difficulty"):
                np.testing.assert_array_equal(arrays[key], baseline[key], strict=True)
            np.testing.assert_allclose(arrays["X"][:, ordinal_numeric], baseline["X"][:, baseline_numeric],
                                       rtol=1e-10, atol=1e-12)
        if split == "train":
            attack_rows = np.flatnonzero(arrays["y_binary"] == BINARY_CODES["Attack"])
            attack = read_array("ann_train", metadata)
            np.testing.assert_array_equal(attack["train_row_indices"], attack_rows, strict=True)
            np.testing.assert_array_equal(attack["X"], arrays["X"][attack_rows], strict=True)
            np.testing.assert_array_equal(attack["y_family"], arrays["y_family"][attack_rows], strict=True)
            with np.load(OUTPUT_DIR / "ann_train.npz", allow_pickle=False) as baseline_attack:
                for key in ("train_row_indices", "y_family"):
                    np.testing.assert_array_equal(attack[key], baseline_attack[key], strict=True)
    if raw_identities() != raw:
        raise RuntimeError("Original inputs changed during validation.")
    write_json(DATA / "validation.json", {
        "raw_sources": raw,
        "preprocessing_artifacts": metadata["artifacts"],
        "shapes_and_counts": metadata["splits"],
        "feature_order_verified": True,
        "all_encoded_inputs_finite": True,
        "fitted_parameters_verified_against_training_only": True,
        "original_38_numeric_columns_match_baseline_within_floating_point_tolerance": True,
        "unseen_category_handling_verified": True,
        "labels_and_row_order_match_frozen_122_column_archives": True,
        "attack_training_indices_verified": True,
        "original_datasets_match_frozen_sha256": True,
    })
    print("Validated 41-column archives, train-only mappings and statistics, labels, and original dataset hashes.", flush=True)


if __name__ == "__main__":
    main()
