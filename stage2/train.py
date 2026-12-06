"""Train the four-family ANN using only the saved attack-only training split."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn

from preprocessing.nsl_kdd import LABELS, read_json, write_json
from .artifacts import (
    ANN_TRAIN_PATH, CLASS_CODES, METADATA_PATH, MODELS_DIR, MODEL_PATH,
    class_counts, identity, load_preprocessor, phase1_identities,
)
from .network import build_network, initialize_network

DEFAULT_CONFIG = Path(__file__).with_name("config.json")


def load_training_arrays(records, features):
    with np.load(ANN_TRAIN_PATH, allow_pickle=False) as saved:
        X, y, rows = saved["X"], saved["y_family"], saved["train_row_indices"]
    if X.shape != (records, features) or y.shape != (records,) or rows.shape != (records,):
        raise ValueError(f"Unexpected attack training shapes X={X.shape}, y={y.shape}, rows={rows.shape}.")
    if not np.isfinite(X).all() or not np.array_equal(np.unique(y), CLASS_CODES):
        raise ValueError("ANN training requires finite features and all four attack-family labels.")
    if rows[0] < 0 or not np.all(rows[1:] > rows[:-1]):
        raise ValueError("ANN training rows must retain the original training order without repetition.")
    return X, y


def train(config):
    phase1 = phase1_identities()
    training_array = identity(ANN_TRAIN_PATH)
    _, names = load_preprocessor()
    architecture = config["architecture"]
    settings = config["training"]
    if architecture["input_features"] != len(names) or architecture["output_classes"] != len(CLASS_CODES):
        raise ValueError("Configured architecture must match Phase 1 feature and label dimensions.")
    if settings["epochs"] < 1:
        raise ValueError("The number of training epochs must be positive.")
    X, y = load_training_arrays(settings["expected_records"], len(names))
    features = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    targets = torch.from_numpy(y.astype(np.int64))

    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(settings["seed"])
    torch.use_deterministic_algorithms(True)
    model = build_network(architecture)
    initialize_network(model, config["initialization"])
    rprop = dict(config["rprop"])
    rprop["etas"] = tuple(rprop["etas"])
    rprop["step_sizes"] = tuple(rprop["step_sizes"])
    optimizer = torch.optim.Rprop(model.parameters(), **rprop)
    loss_function = nn.CrossEntropyLoss()

    model.train()
    started = perf_counter()
    print(f"Training on {len(y):,} rows × {len(names)} features. Class counts {class_counts(y)}.", flush=True)
    for epoch in range(1, settings["epochs"] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(features), targets)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
        if epoch == 1:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 30 == 0 or epoch == settings["epochs"]:
            print(f"Epoch {epoch:3d}/{settings['epochs']} loss before update {loss.item():.6f}", flush=True)
    fit_seconds = perf_counter() - started

    model.eval()
    with torch.inference_mode():
        logits = model(features)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("The final network produced non-finite training logits.")
        train_loss = loss_function(logits, targets).item()
        train_accuracy = (logits.argmax(dim=1) == targets).float().mean().item()
    if phase1_identities() != phase1 or identity(ANN_TRAIN_PATH) != training_array:
        raise RuntimeError("Phase 1 inputs changed during training.")

    metadata = {
        "training_status": "completed",
        "checkpoint_format": "PyTorch state_dict",
        "configuration": config,
        "feature_names": names,
        "label_mappings": LABELS,
        "training_array": training_array,
        "preprocessing_artifacts": phase1,
        "training_records": len(y),
        "training_class_counts": class_counts(y),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "epochs_completed": epoch,
        "optimizer": "torch.optim.Rprop",
        "optimizer_updates_per_epoch": 1,
        "loss": "unweighted torch.nn.CrossEntropyLoss",
        "sampling": "All attack-only training rows in saved order, once per epoch",
        "device": "cpu",
        "dtype": "float32",
        "deterministic_algorithms": True,
        "initial_training_loss": initial_loss,
        "final_training_loss": train_loss,
        "final_training_accuracy": train_accuracy,
        "fit_seconds": round(fit_seconds, 3),
        "library_versions": {
            name: version(name) for name in ("torch", "numpy", "pandas", "scikit-learn", "scipy", "joblib")
        },
        "torch_build": str(torch.__version__),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    MODELS_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS_DIR) as temporary:
        model_file = Path(temporary) / MODEL_PATH.name
        metadata_file = Path(temporary) / METADATA_PATH.name
        torch.save(model.state_dict(), model_file)
        metadata["model"] = {**identity(model_file), "path": MODEL_PATH.relative_to(MODELS_DIR.parent).as_posix()}
        write_json(metadata_file, metadata)
        model_file.replace(MODEL_PATH)
        metadata_file.replace(METADATA_PATH)
    print(f"Saved {MODEL_PATH}. Final training loss {train_loss:.6f}. Fit time {fit_seconds:.2f} s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    train(read_json(parser.parse_args().config))


if __name__ == "__main__":
    main()
