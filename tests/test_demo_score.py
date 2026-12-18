"""demo.score_url(): the data the CLI demo and app.py show for one URL."""
import unittest

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import demo
from src import config, data, features, risk, url_extractor
from src.models import logreg
from tests.helpers import synthetic_df


class ScoreUrlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = features.add_features(synthetic_df(n_unique=400))
        groups = data.group_ids(df)
        train_idx, test_idx = data.split_index(df)
        cols = features.build_feature_sets(df.loc[train_idx])[features.PRIMARY_FEATURE_SET]
        X, y = df.loc[train_idx, cols], data.get_target(df).loc[train_idx]
        rf = lambda: RandomForestClassifier(n_estimators=10, random_state=config.RANDOM_STATE)
        cls.ctx = {"df": df, "test_idx": test_idx, "cols": cols,
                   "forest": rf().fit(X, y),
                   "calibrated": risk.calibrate(rf(), X, y, groups=groups.loc[train_idx]),
                   "models": {"Logistic Regression": logreg.train(X, y),
                              "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)},
                   "tables": url_extractor.build_tables(df)}
        cls.ctx["models"] = {"Logistic Regression": cls.ctx["models"]["Logistic Regression"],
                             "Random Forest": cls.ctx["calibrated"],
                             "Decision Tree": cls.ctx["models"]["Decision Tree"]}
        # The real dataset's URLs are already normalized (lowercase, with a scheme);
        # synthetic ones may have capitals, so take a held-out URL that normalize() keeps.
        idx = next(i for i in test_idx if url_extractor.normalize(df.loc[i, "URL"]) == df.loc[i, "URL"])
        cls.test_url = df.loc[idx, "URL"]
        cls.test_label = "phishing" if data.get_target(df).loc[idx] == 1 else "legitimate"

    def check_common(self, out):
        self.assertTrue(0.0 <= out["score"] <= 1.0)
        self.assertEqual(out["band"], risk.risk_level(out["score"]))
        self.assertEqual(out["predicted"], "phishing" if out["score"] >= 0.5 else "legitimate")
        self.assertEqual(len(out["reasons"]), 3)
        self.assertEqual(list(out["reasons"].columns),
                         ["feature", "value", "contribution", "pushes_towards"])
        self.assertEqual([m["name"] for m in out["models"]],
                         ["Logistic Regression", "Random Forest", "Decision Tree"])
        for m in out["models"]:
            self.assertTrue(0.0 <= m["score"] <= 1.0)
            self.assertEqual(m["band"], risk.risk_level(m["score"]))
            self.assertEqual(m["predicted"], "phishing" if m["score"] >= 0.5 else "legitimate")
        rf = next(m for m in out["models"] if m["name"] == "Random Forest")
        self.assertAlmostEqual(rf["score"], out["score"])  # the served score is the calibrated forest

    def test_reasons_follow_the_chosen_model(self):
        out = demo.score_url(self.test_url, self.ctx, explain_with="Logistic Regression")
        lr = next(m for m in out["models"] if m["name"] == "Logistic Regression")
        self.assertEqual(out["reasons"].attrs["risk_score"], lr["score"])
        self.assertEqual(len(out["reasons"]), 3)

    def test_without_models_only_the_forest_score(self):
        out = demo.score_url(self.test_url, {**self.ctx, "models": {}})
        self.assertEqual(out["models"], [])
        self.assertTrue(0.0 <= out["score"] <= 1.0)

    def test_held_out_url_has_true_label(self):
        out = demo.score_url(self.test_url, self.ctx)
        self.check_common(out)
        self.assertEqual(out["source"], "held-out")
        self.assertEqual(out["label"], self.test_label)

    def test_new_url_is_outside_with_unknown_label(self):
        out = demo.score_url("  HTTP://login-check.example-verify.xyz/a?id=1 ", self.ctx)
        self.check_common(out)
        self.assertEqual(out["source"], "outside")
        self.assertEqual(out["label"], "unknown")
        self.assertTrue(out["changed"])
        self.assertFalse(out["bare_homepage"])

    def test_not_a_url_raises_value_error(self):
        with self.assertRaises(ValueError):
            demo.score_url("   ", self.ctx)


if __name__ == "__main__":
    unittest.main()
