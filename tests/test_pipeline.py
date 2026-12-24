"""Regression checks for leakage, data retention, and inference edge cases."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import burnout


class PipelineTests(unittest.TestCase):
    def test_training_statistics_and_unseen_categories(self):
        train = pd.DataFrame({"work_hours": [1., 2., np.nan, 4.], "job_role": ["A", "B", np.nan, "A"]})
        pipeline = burnout.make_models(train)["Linear Regression"]
        pipeline.fit(train, pd.Series([10., 20., 25., 40.]))
        numeric = pipeline.named_steps["preprocessor"].named_transformers_["numeric"]
        mean_before = numeric.named_steps["scaler"].mean_.copy()
        encoder = pipeline.named_steps["preprocessor"].named_transformers_["categorical"].named_steps["encoder"]
        categories_before = encoder.categories_[0].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            prediction = pipeline.predict(pd.DataFrame({"work_hours": [1000000., np.nan], "job_role": ["NEW", np.nan]}))
        self.assertTrue(np.isfinite(prediction).all())
        np.testing.assert_allclose(mean_before, numeric.named_steps["scaler"].mean_)
        self.assertAlmostEqual(mean_before[0], 2.25)
        np.testing.assert_array_equal(categories_before, encoder.categories_[0])
        self.assertNotIn("NEW", encoder.categories_[0])

    def test_extremes_retained_and_outcome_excluded(self):
        frame = pd.DataFrame({"employee_id": ["A", "B", "C"], "burnout_score": [10, 50, 1000],
                              "attrition_risk": ["Low", "Medium", "High"], "hours": [1, 2, 9999]})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.csv"
            frame.to_csv(path, index=False)
            cleaned, audit = burnout.load_data(path)
        self.assertEqual(audit["retained_rows"], 3)
        X, y = burnout.make_features(cleaned)
        self.assertNotIn("attrition_risk", X)
        self.assertNotIn("burnout_score", X)
        self.assertEqual(y.max(), 1000)

    def test_conflicting_identity_rejected(self):
        frame = pd.DataFrame({"employee_id": ["A", "A"], "burnout_score": [10, 50],
                              "attrition_risk": ["Low", "Medium"]})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.csv"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "employee IDs"):
                burnout.load_data(path)

    def test_forward_selection_keeps_signal_and_drops_noise(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(200, 4)), columns=["noise_a", "strong", "noise_b", "weak"])
        y = pd.Series(10 * X["strong"] + 4 * X["weak"] + rng.normal(size=200))
        self.assertEqual(burnout.forward_select(X, y), ["strong", "weak"])

    def test_forward_selection_never_sees_validation_records(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(100, 2)), columns=[burnout.SATISFACTION, burnout.PRODUCTIVITY])
        X["hours"] = rng.normal(size=100)
        y = pd.Series(5 * X["hours"] + rng.normal(size=100))
        seen = []
        original = burnout.forward_select

        def spy(X_fit, y_fit):
            seen.append(set(X_fit.index))
            return original(X_fit, y_fit)

        burnout.forward_select = spy
        try:
            burnout.compare_feature_sets(X.iloc[:80], y.iloc[:80], X.iloc[80:], y.iloc[80:])
        finally:
            burnout.forward_select = original
        self.assertEqual([len(s) for s in seen], [64] * 5 + [80])
        self.assertTrue(all(s.isdisjoint(range(80, 100)) for s in seen))


class DemoTests(unittest.TestCase):
    def test_demo_runs_and_matches_the_study(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        before = float(app.metric[0].value)
        app.slider[0].set_value(1.5).run()
        self.assertFalse(app.exception)
        self.assertGreater(float(app.metric[0].value), before)

        study = json.loads((ROOT / "reports" / "experiment.json").read_text(encoding="utf-8"))["feature_study"]
        import app as demo
        self.assertEqual(set(demo.FEATURES), set(study["forward_selected_features"]))


if __name__ == "__main__":
    unittest.main()
