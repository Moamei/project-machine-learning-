from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from benchmark import compute_metrics, target_column
from train_models import metrics_for, model_suite, remove_duplicate_records


class ModelPipelineTests(unittest.TestCase):
    def test_preprocessing_supports_missing_and_unseen_values(self) -> None:
        features = pd.DataFrame(
            {
                "age": [20, 30, 40, 50, 25, 35, 45, 55],
                "symptom": ["yes", "no", "yes", "no", "yes", "no", "yes", "no"],
            }
        )
        labels = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
        features.loc[0, "age"] = np.nan
        estimator = model_suite()["Decision tree"]
        estimator.fit(features, labels)
        prediction = estimator.predict(pd.DataFrame([{"age": 33, "symptom": "unknown"}]))
        self.assertEqual(prediction.shape, (1,))

    def test_binary_metrics_return_all_six_measures(self) -> None:
        result = metrics_for(
            pd.Series([0, 0, 1, 1]),
            np.asarray([0, 1, 1, 1]),
            np.asarray([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9]]),
        )
        self.assertEqual(
            set(result),
            {"accuracy", "precision", "recall", "f1", "roc_auc", "auprc"},
        )

    def test_target_column_lookup_is_case_insensitive(self) -> None:
        self.assertEqual(
            target_column(pd.DataFrame(columns=["AGE", "Outcome"]), ["outcome"], "D9"),
            "Outcome",
        )

    def test_multiclass_benchmark_metrics(self) -> None:
        result = compute_metrics(
            pd.Series([0, 1, 2, 0, 1, 2]),
            np.asarray([0, 1, 2, 0, 0, 2]),
            np.asarray(
                [
                    [0.8, 0.1, 0.1],
                    [0.1, 0.8, 0.1],
                    [0.1, 0.1, 0.8],
                    [0.7, 0.2, 0.1],
                    [0.4, 0.5, 0.1],
                    [0.1, 0.2, 0.7],
                ]
            ),
            np.asarray([0, 1, 2]),
        )
        self.assertEqual(len(result), 6)

    def test_binary_metrics_accept_string_labels(self) -> None:
        result = compute_metrics(
            pd.Series(["Negative", "Positive", "Negative", "Positive"]),
            np.asarray(["Negative", "Positive", "Negative", "Negative"]),
            np.asarray([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.6, 0.4]]),
            np.asarray(["Negative", "Positive"]),
        )
        self.assertAlmostEqual(result["auprc"], 1.0)

    def test_exact_duplicate_records_are_removed(self) -> None:
        features = pd.DataFrame({"value": [1, 1, 2]})
        labels = pd.Series([0, 0, 1])
        clean_features, clean_labels, removed = remove_duplicate_records(features, labels)
        self.assertEqual(len(clean_features), 2)
        self.assertEqual(clean_labels.tolist(), [0, 1])
        self.assertEqual(removed, 1)

    def test_conflicting_targets_for_same_features_are_rejected(self) -> None:
        features = pd.DataFrame({"value": [1, 1]})
        labels = pd.Series([0, 1])
        with self.assertRaises(ValueError):
            remove_duplicate_records(features, labels)


if __name__ == "__main__":
    unittest.main()
