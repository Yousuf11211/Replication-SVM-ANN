"""Fit the binary Stage 1 SVC from the saved Phase 1 training array."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
from sklearn.svm import SVC

from preprocessing.nsl_kdd import BINARY_CODES, OUTPUT_DIR, read_json, write_json
from .artifacts import (
    METADATA_PATH, MODELS_DIR, MODEL_PATH, STAGE_CONFIG, class_counts, identity,
    load_encoded_split, load_preprocessor, phase1_identity, sha256,
)


def train(smoke_test):
    config = read_json(STAGE_CONFIG)
    phase1 = phase1_identity()
    _, names = load_preprocessor()
    train_path = OUTPUT_DIR / "train.npz"
    training_data = identity(train_path)
    X, y = load_encoded_split(train_path, config["expected_train_shape"], names)

    if smoke_test:
        smoke = config["smoke_test"]
        rng = np.random.default_rng(smoke["random_seed"])
        indices = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(y == code), size=smoke["training_rows_per_class"], replace=False)
            for code in BINARY_CODES.values()
        ]))
        X, y = X.iloc[indices], y[indices]

    model = SVC(**config["svc_parameters"])
    mode = "Smoke test" if smoke_test else "Full training"
    print(f"{mode} uses {len(X):,} rows and {X.shape[1]} features. Class counts {class_counts(y)}.", flush=True)
    started = perf_counter()
    model.fit(X, y)
    fit_seconds = perf_counter() - started
    if model.fit_status_ != 0 or model.feature_names_in_.tolist() != names:
        raise RuntimeError("SVC did not finish successfully with the expected feature order.")
    print(f"Fit completed in {fit_seconds:.2f} s with {len(model.support_):,} support vectors.", flush=True)

    if smoke_test:
        predictions = model.predict(X)
        if predictions.shape != y.shape or not np.isin(predictions, list(BINARY_CODES.values())).all():
            raise RuntimeError("Smoke test returned invalid predictions.")
        print(f"Smoke-test prediction counts {class_counts(predictions)}. No model files written.")
        return

    if phase1_identity() != phase1 or identity(train_path) != training_data:
        raise RuntimeError("Phase 1 inputs changed during training.")

    MODELS_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS_DIR) as temp:
        staged = Path(temp) / MODEL_PATH.name
        joblib.dump(model, staged, compress=3)
        metadata = {
            "training_status": "completed",
            "algorithm": config["algorithm"],
            "solver": "scikit-learn bundled LIBSVM",
            "kernel": model.kernel,
            "gamma": model.gamma,
            "C": model.C,
            "C_assumption": config["paper"]["C"],
            "training_records": len(X),
            "input_features": model.n_features_in_,
            "class_mapping": BINARY_CODES,
            "training_class_counts": class_counts(y),
            "training_array": training_data,
            "preprocessing_artifacts": phase1,
            "training_config": config,
            "resolved_svc_parameters": model.get_params(),
            "probability_estimation": False,
            "random_seed": {
                "full_fit": None,
                "smoke_test": config["smoke_test"]["random_seed"],
            },
            "library_versions": {
                name: version(name) for name in ("scikit-learn", "numpy", "scipy", "pandas", "joblib")
            },
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "fit_seconds": round(fit_seconds, 3),
            "solver_iterations": model.n_iter_.tolist(),
            "support_vectors_by_class": dict(zip(BINARY_CODES, model.n_support_.tolist(), strict=True)),
            "model": {"path": MODEL_PATH.relative_to(MODELS_DIR.parent).as_posix(), "sha256": sha256(staged)},
        }
        staged_metadata = Path(temp) / METADATA_PATH.name
        write_json(staged_metadata, metadata)
        staged.replace(MODEL_PATH)
        staged_metadata.replace(METADATA_PATH)
    print(f"Saved {MODEL_PATH} and {METADATA_PATH}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Fit a 512-row sample of training data only.")
    train(parser.parse_args().smoke_test)


if __name__ == "__main__":
    main()
