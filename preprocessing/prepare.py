"""Create model-ready NSL-KDD arrays and persist the fitted preprocessor."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from .nsl_kdd import (
    BINARY_CODES,
    CONFIG_DIR,
    FEATURES,
    OUTPUT_DIR,
    ROOT,
    encode_targets,
    load_datasets,
    make_preprocessor,
    require_known_labels,
    write_json,
)


def main():
    datasets = load_datasets()
    require_known_labels(datasets)
    preprocessor = make_preprocessor().fit(datasets["train"][FEATURES])
    feature_names = preprocessor.get_feature_names_out().tolist()

    with TemporaryDirectory(dir=ROOT) as temporary:
        staging = Path(temporary)
        for split, frame in datasets.items():
            matrix = preprocessor.transform(frame[FEATURES])
            binary, family = encode_targets(frame)
            np.savez_compressed(
                staging / f"{split}.npz",
                X=matrix,
                y_binary=binary,
                y_family=family,
                attack_label=frame["attack_label"].to_numpy(dtype=str),
                difficulty=frame["difficulty"].to_numpy(),
            )
            if split == "train":
                attack_rows = np.flatnonzero(binary == BINARY_CODES["Attack"])
                np.savez_compressed(
                    staging / "ann_train.npz",
                    X=matrix[attack_rows],
                    y_family=family[attack_rows],
                    train_row_indices=attack_rows,
                )

        joblib.dump(preprocessor, staging / "preprocessor.joblib", compress=3)
        write_json(staging / "feature_names.json", feature_names)
        OUTPUT_DIR.mkdir(exist_ok=True)
        for filename in ("train.npz", "test.npz", "ann_train.npz", "preprocessor.joblib"):
            (staging / filename).replace(OUTPUT_DIR / filename)
        (staging / "feature_names.json").replace(CONFIG_DIR / "feature_names.json")

    print(f"Saved train, test, and attack-only ANN training arrays with {len(feature_names)} features.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from error
