"""Train only the new 41-feature SVM and/or attack-family ANN."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.svm import SVC
from torch import nn

from preprocessing.nsl_kdd import BINARY_CODES, FAMILY_CODES, FEATURES, LABELS, ROOT, read_json, write_json
from stage2.network import build_network, initialize_network
from .common import (
    ANN_METADATA, ANN_MODEL, ATTACK_TRAIN_RECORDS, BASELINE_ANN, BASELINE_SVM, DATA, MODELS, PREPROCESSOR,
    SVM_METADATA, SVM_MODEL, class_counts, environment, identity, preprocessing_metadata,
    read_array, verify_identity, verify_split_labels,
)


def save_model(model, model_path, metadata_path, metadata, serialize):
    MODELS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as temp:
        staged = Path(temp) / model_path.name
        serialize(model, staged)
        metadata["model"] = identity(staged) | {"path": model_path.relative_to(ROOT).as_posix()}
        metadata_file = Path(temp) / metadata_path.name
        write_json(metadata_file, metadata)
        staged.replace(model_path)
        metadata_file.replace(metadata_path)
    print(f"Saved {model_path.name}. Fit time {metadata['fit_seconds']:.3f} s.", flush=True)


def train_svm(arrays, preprocessing):
    reference = read_json(BASELINE_SVM)
    parameters = reference["training_config"]["svc_parameters"]
    model = SVC(**parameters)
    if model.get_params() != reference["resolved_svc_parameters"]:
        raise ValueError("Resolved SVC parameters differ from the frozen run. Use its Python dependencies.")
    X = pd.DataFrame(arrays["X"], columns=FEATURES, copy=False)
    y = arrays["y_binary"]
    print(f"Fitting a new 41-column SVM on {len(X):,} original training rows.", flush=True)
    started = perf_counter()
    model.fit(X, y)
    elapsed = perf_counter() - started
    if model.fit_status_ != 0 or model.feature_names_in_.tolist() != FEATURES:
        raise RuntimeError("The new SVC did not finish successfully with the expected columns.")
    verify_identity(DATA / "train.npz", preprocessing["artifacts"]["train"])
    verify_identity(PREPROCESSOR, preprocessing["artifacts"]["preprocessor"])
    save_model(model, SVM_MODEL, SVM_METADATA, {
        "training_status": "completed",
        "configuration_source": identity(BASELINE_SVM),
        "svc_parameters": parameters,
        "resolved_svc_parameters": model.get_params(),
        "training_records": len(y),
        "training_class_counts": class_counts(y, BINARY_CODES),
        "training_array": preprocessing["artifacts"]["train"],
        "preprocessor": preprocessing["artifacts"]["preprocessor"],
        "feature_names": FEATURES,
        "label_mappings": LABELS,
        "fit_seconds": elapsed,
        "support_vectors": len(model.support_),
        "support_vectors_by_class": dict(zip(BINARY_CODES, model.n_support_.tolist(), strict=True)),
        "solver_iterations": model.n_iter_.tolist(),
        "environment": environment("numpy", "pandas", "scikit-learn", "scipy", "joblib"),
    }, lambda estimator, path: joblib.dump(estimator, path, compress=3))


def train_ann(arrays, preprocessing):
    config = read_json(BASELINE_ANN)["configuration"]
    config["architecture"]["input_features"] = len(FEATURES)
    settings = config["training"]
    attack = read_array("ann_train", preprocessing)
    expected = np.flatnonzero(arrays["y_binary"] == BINARY_CODES["Attack"])
    np.testing.assert_array_equal(attack["train_row_indices"], expected, strict=True)
    np.testing.assert_array_equal(attack["X"], arrays["X"][expected], strict=True)
    np.testing.assert_array_equal(attack["y_family"], arrays["y_family"][expected], strict=True)
    if len(expected) != settings["expected_records"] or len(expected) != ATTACK_TRAIN_RECORDS:
        raise ValueError("Expected 58,630 attack-only training rows.")
    labels = attack["y_family"]
    X = torch.from_numpy(np.ascontiguousarray(attack["X"], dtype=np.float32))
    y = torch.from_numpy(labels.astype(np.int64))

    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(settings["seed"])
    torch.use_deterministic_algorithms(True)
    model = build_network(config["architecture"])
    initialize_network(model, config["initialization"])
    rprop = dict(config["rprop"])
    rprop["etas"] = tuple(rprop["etas"])
    rprop["step_sizes"] = tuple(rprop["step_sizes"])
    optimizer = torch.optim.Rprop(model.parameters(), **rprop)
    loss_function = nn.CrossEntropyLoss()
    model.train()
    started = perf_counter()
    print(f"Fitting a new 41-input ANN on {len(y):,} attack rows.", flush=True)
    for epoch in range(1, settings["epochs"] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(X), y)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at epoch {epoch}.")
        if epoch == 1:
            first_loss = loss.item()
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 30 == 0 or epoch == settings["epochs"]:
            print(f"Epoch {epoch:3d}/{settings['epochs']} loss before update {loss.item():.6f}", flush=True)
    elapsed = perf_counter() - started
    model.eval()
    with torch.inference_mode():
        logits = model(X)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite logits in the fitted ANN.")
        final_loss = loss_function(logits, y).item()
        train_accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    verify_identity(DATA / "ann_train.npz", preprocessing["artifacts"]["ann_train"])
    verify_identity(PREPROCESSOR, preprocessing["artifacts"]["preprocessor"])
    save_model(model.state_dict(), ANN_MODEL, ANN_METADATA, {
        "training_status": "completed",
        "configuration_source": identity(BASELINE_ANN),
        "configuration": config,
        "training_records": len(y),
        "training_class_counts": class_counts(labels, FAMILY_CODES),
        "training_array": preprocessing["artifacts"]["ann_train"],
        "preprocessor": preprocessing["artifacts"]["preprocessor"],
        "feature_names": FEATURES,
        "label_mappings": LABELS,
        "epochs_completed": epoch,
        "optimizer": "torch.optim.Rprop",
        "optimizer_updates_per_epoch": 1,
        "loss": "unweighted torch.nn.CrossEntropyLoss",
        "device": "cpu",
        "dtype": "float32",
        "deterministic_algorithms": True,
        "checkpoint_format": "PyTorch state_dict",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "fit_seconds": elapsed,
        "initial_training_loss": first_loss,
        "final_training_loss": final_loss,
        "final_training_accuracy": train_accuracy,
        "environment": environment("numpy", "pandas", "torch", "scikit-learn", "scipy", "joblib"),
    }, torch.save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("svm", "ann", "both"), default="both", nargs="?")
    stage = parser.parse_args().stage
    metadata = preprocessing_metadata()
    verify_identity(PREPROCESSOR, metadata["artifacts"]["preprocessor"])
    arrays = read_array("train", metadata)
    verify_split_labels(arrays)
    if stage in ("both", "svm"):
        train_svm(arrays, metadata)
    if stage in ("both", "ann"):
        train_ann(arrays, metadata)


if __name__ == "__main__":
    main()
