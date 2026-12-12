"""Risk bands, band_table and the grouped calibration comparison."""
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

from src import data, evaluate, features, risk
from tests.helpers import synthetic_df

COLS = ["URLLength", "url_path_depth", "NoOfSubDomain"]


class RiskBandTest(unittest.TestCase):
    def test_boundaries_belong_to_the_upper_band(self):
        cases = {0.0: "Low", np.nextafter(risk.LOW_MAX, 0): "Low", risk.LOW_MAX: "Medium",
                 np.nextafter(risk.HIGH_MIN, 0): "Medium", risk.HIGH_MIN: "High", 1.0: "High"}
        for score, band in cases.items():
            self.assertEqual(risk.risk_level(score), band, score)
        self.assertEqual(list(risk.risk_levels(list(cases))), list(cases.values()))

    def test_band_table_counts(self):
        y = [0, 0, 1, 0, 1, 1]
        scores = [0.0, 0.1, risk.LOW_MAX, 0.5, risk.HIGH_MIN, 1.0]
        table = risk.band_table(y, scores).set_index("band")
        self.assertEqual(list(table.index), risk.LEVELS)
        self.assertEqual(table["n_urls"].tolist(), [2, 2, 2])
        self.assertEqual(table["n_phishing"].tolist(), [0, 1, 2])
        self.assertEqual(table["n_legit"].tolist(), [2, 1, 0])
        self.assertEqual(table["phishing_rate"].tolist(), [0.0, 0.5, 1.0])
        self.assertAlmostEqual(table["share_of_urls"].sum(), 1.0)

    def test_band_table_empty_band(self):
        table = risk.band_table([0, 1], [0.0, 1.0]).set_index("band")
        self.assertEqual(table.loc["Medium", "n_urls"], 0)
        self.assertTrue(np.isnan(table.loc["Medium", "phishing_rate"]))


class GroupedCalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = features.add_features(synthetic_df(n_unique=400))
        cls.y = data.get_target(df)
        df["URLLength"] = df["URLLength"] + 2.0 * cls.y
        cls.X = df[COLS]
        cls.groups = data.group_ids(df)

    def test_report_scores_every_row_for_every_method(self):
        table, scores = risk.calibration_report(
            LogisticRegression(), self.X, self.y, groups=self.groups)
        self.assertEqual(list(table.index), risk.CALIBRATION_METHODS)
        for method in risk.CALIBRATION_METHODS:
            self.assertEqual(len(scores[method]), len(self.X))
            self.assertTrue(((scores[method] >= 0) & (scores[method] <= 1)).all(), method)

    def test_folds_keep_url_groups_together(self):
        for train, valid in evaluate.cv_folds(self.X, self.y, self.groups):
            self.assertFalse(set(self.groups.iloc[train]) & set(self.groups.iloc[valid]))

    def test_calibrate_uses_the_configured_method(self):
        model = risk.calibrate(LogisticRegression(), self.X, self.y, groups=self.groups)
        self.assertEqual(model.method, risk.CALIBRATION)
        scores = risk.risk_score(model, self.X)
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())


if __name__ == "__main__":
    unittest.main()
