"""Routing, feature-order, input-format, and saved artifact tests."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from preprocessing.nsl_kdd import FEATURES, OUTPUT_DIR, ROOT
from .predict import FINAL_CLASSES, TwoStageIDS, read_traffic


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.names = [f"feature_{i}" for i in range(122)]
        self.svm = Mock(feature_names=self.names, metadata={"preprocessing_artifacts": []})
        self.ann = Mock(feature_names=self.names, metadata={"preprocessing_artifacts": []})
        with patch("two_stage.predict.BinarySVM", return_value=self.svm):
            with patch("two_stage.predict.AttackANN", return_value=self.ann):
                self.ids = TwoStageIDS()
        self.encoded = pd.DataFrame(
            np.arange(4 * 122).reshape(4, 122), columns=self.names, index=[4, 4, 9, 4]
        )

    def test_all_normal_skips_ann(self):
        self.svm.predict_encoded.return_value = np.zeros(4, dtype=int)
        result = self.ids.predict_encoded(self.encoded)
        np.testing.assert_array_equal(result.labels, ["Normal"] * 4)
        np.testing.assert_array_equal(result.stage1_codes, [0, 0, 0, 0])
        self.ann.predict_encoded.assert_not_called()

    def test_all_attack_maps_all_four_labels(self):
        self.svm.predict_encoded.return_value = np.ones(4, dtype=int)
        self.ann.predict_encoded.return_value = np.arange(4)
        result = self.ids.predict_encoded(self.encoded.to_numpy())
        np.testing.assert_array_equal(result.labels, FINAL_CLASSES[1:])
        np.testing.assert_array_equal(
            self.ann.predict_encoded.call_args.args[0].to_numpy(), self.encoded.to_numpy()
        )

    def test_mixed_routes_positionally_with_duplicate_indices(self):
        self.svm.predict_encoded.return_value = np.array([1, 0, 1, 0])
        self.ann.predict_encoded.return_value = np.array([3, 1])
        result = self.ids.predict_encoded(self.encoded)
        np.testing.assert_array_equal(result.labels, ["Probe", "Normal", "R2L", "Normal"])
        pd.testing.assert_frame_equal(self.ann.predict_encoded.call_args.args[0], self.encoded.iloc[[0, 2]])

    def test_empty_raw_and_encoded_skip_both_models(self):
        for result in (
            self.ids.predict(pd.DataFrame(columns=FEATURES)),
            self.ids.predict_encoded(self.encoded.iloc[:0]),
            self.ids.predict_encoded(np.empty((0, 122))),
        ):
            self.assertEqual(result.labels.shape, (0,))
            self.assertEqual(result.stage1_codes.shape, (0,))
        self.svm.encode.assert_not_called()
        self.svm.predict_encoded.assert_not_called()
        self.ann.predict_encoded.assert_not_called()

    def test_encoded_feature_order_and_width(self):
        with self.assertRaisesRegex(ValueError, "feature order"):
            self.ids.predict_encoded(self.encoded.iloc[:, ::-1])
        with self.assertRaisesRegex(ValueError, "122 columns"):
            self.ids.predict_encoded(np.zeros((2, 121)))
        self.svm.predict_encoded.assert_not_called()

    def test_single_raw_record(self):
        self.svm.encode.return_value = self.encoded.iloc[:1]
        self.svm.predict_encoded.return_value = np.array([1])
        self.ann.predict_encoded.return_value = np.array([2])
        self.assertEqual(self.ids.predict_one(dict.fromkeys(FEATURES, 0)), "U2R")
        self.assertEqual(len(self.svm.encode.call_args.args[0]), 1)

    def test_incompatible_saved_metadata_is_rejected(self):
        self.ann.metadata = {"preprocessing_artifacts": [{"sha256": "different"}]}
        with patch("two_stage.predict.BinarySVM", return_value=self.svm):
            with patch("two_stage.predict.AttackANN", return_value=self.ann):
                with self.assertRaisesRegex(ValueError, "same Phase 1"):
                    TwoStageIDS()


class InputAndArtifactTests(unittest.TestCase):
    def test_raw_delimiters_and_header_order(self):
        record = dict.fromkeys(FEATURES, 0)
        record.update(protocol_type="tcp", service="http", flag="SF")
        values = list(record.values())
        with TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary) / "sample.txt"
            for delimiter in (",", "\t"):
                for header in (False, True):
                    with self.subTest(delimiter=delimiter, header=header):
                        with path.open("w", newline="", encoding="utf-8") as handle:
                            writer = csv.writer(handle, delimiter=delimiter)
                            if header:
                                writer.writerow(reversed(FEATURES))
                                writer.writerow(reversed(values))
                            else:
                                writer.writerow([*values, "land", 1])
                        self.assertEqual(read_traffic(path).iloc[0].to_dict(), record)

    def test_actual_models_load_and_predict_together(self):
        ids = TwoStageIDS()
        self.assertEqual(len(ids.feature_names), 122)
        with np.load(OUTPUT_DIR / "test.npz", allow_pickle=False) as data:
            result = ids.predict_encoded(data["X"][:16])
        self.assertEqual(result.labels.shape, (16,))
        self.assertTrue(np.isin(result.labels, FINAL_CLASSES).all())
        np.testing.assert_array_equal(result.labels != "Normal", result.stage1_codes == 1)


if __name__ == "__main__":
    unittest.main()
