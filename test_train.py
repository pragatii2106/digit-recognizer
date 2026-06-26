"""
test_train.py

Tests for train.py. These don't check exact accuracy numbers (model
training has some randomness, and accuracy thresholds make tests
flaky) — they check that the data and the pipeline are *structurally*
correct: right shapes, right value ranges, every model can actually
fit and predict, and the results dictionary has the keys
visualize.py expects.

Run with:
    python3 -m unittest test_train.py -v
"""

import unittest

import numpy as np

from train import MODELS, evaluate_models, load_data


class TestLoadData(unittest.TestCase):
    def test_shapes_and_ranges(self):
        X, y = load_data()
        self.assertEqual(X.shape, (1797, 64))
        self.assertEqual(y.shape, (1797,))
        self.assertEqual(set(np.unique(y)), set(range(10)))

    def test_pixel_values_are_non_negative(self):
        # The digits dataset stores pixel intensities; they should
        # never be negative.
        X, _ = load_data()
        self.assertTrue((X >= 0).all())


class TestEvaluateModels(unittest.TestCase):
    """
    Uses only a small subset of the data and one cheap model, so this
    test suite runs in well under a second instead of retraining an
    SVM and an MLP on the full dataset every time.
    """

    def setUp(self):
        X, y = load_data()
        # Take a small, class-balanced-ish subset just to keep this fast.
        self.X_small, self.y_small = X[:200], y[:200]

    def test_returns_expected_structure(self):
        from sklearn.linear_model import LogisticRegression

        tiny_models = {"Logistic Regression": LogisticRegression(max_iter=2000)}
        results, fitted_models, split = evaluate_models(
            self.X_small, self.y_small, models=tiny_models, cv_folds=3
        )

        self.assertIn("Logistic Regression", results)
        for key in ("cv_mean_accuracy", "cv_std_accuracy", "test_accuracy"):
            self.assertIn(key, results["Logistic Regression"])
            self.assertTrue(0.0 <= results["Logistic Regression"][key] <= 1.0)

        self.assertIn("Logistic Regression", fitted_models)
        self.assertEqual(len(split), 4)  # X_train, X_test, y_train, y_test

    def test_every_configured_model_can_fit_and_predict(self):
        """Smoke test: every model in MODELS should run without
        crashing and produce valid digit predictions (0-9), even on
        a tiny dataset. Catches API-breakage from library updates."""
        for name, model in MODELS.items():
            model.fit(self.X_small, self.y_small)
            preds = model.predict(self.X_small[:10])
            self.assertEqual(len(preds), 10)
            self.assertTrue(all(0 <= p <= 9 for p in preds), f"{name} predicted an invalid label")


if __name__ == "__main__":
    unittest.main()
