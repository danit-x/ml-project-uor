"""Explanation paths for every model family: LR, SVM (linear) and DT (SHAP)."""
import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src import data, explain, features
from src.models import logreg, svm
from tests.helpers import synthetic_df

COLS = ["URLLength", "url_path_depth", "NoOfSubDomain"]


class ExplainPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = features.add_features(synthetic_df(n_unique=400))
        cls.y = data.get_target(df)
        df["URLLength"] = df["URLLength"] + 2.0 * cls.y  # learnable signal
        cls.X = df[COLS]
        cls.lr = logreg.train(cls.X, cls.y)
        cls.svm = svm.train(cls.X, cls.y)
        cls.tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(cls.X, cls.y)
        cls.sample = cls.X.iloc[:20]

    def check_one_url(self, model):
        row = self.sample.iloc[[0]]
        table = explain.explain_one(model, row, model.predict_proba(row)[0, 1], top=3)
        self.assertEqual(set(table["feature"]), set(COLS))
        self.assertIn(table.attrs["risk_level"], ("Low", "Medium", "High"))

    def test_logreg_contributions_add_up_to_log_odds(self):
        contrib = explain.contributions(self.lr, self.sample)
        total = contrib.sum(axis=1) + self.lr[-1].intercept_[0]
        np.testing.assert_allclose(total, self.lr.decision_function(self.sample))
        self.check_one_url(self.lr)

    def test_svm_contributions_add_up_to_mean_fold_margin(self):
        contrib = explain.contributions(self.svm, self.sample)
        folds = [c.estimator for c in self.svm.calibrated_classifiers_]
        margin = np.mean([f.decision_function(self.sample) for f in folds], axis=0)
        intercept = np.mean([f[-1].intercept_[0] for f in folds])
        np.testing.assert_allclose(contrib.sum(axis=1) + intercept, margin)
        self.check_one_url(self.svm)

    def test_svm_importance_ranks_the_signal_first(self):
        table = explain.linear_importance(self.svm, self.sample)
        self.assertEqual(table.loc[0, "feature"], "URLLength")
        self.assertGreater(table.loc[0, "coefficient"], 0)

    def test_tree_uses_shap_and_adds_up_to_probability(self):
        contrib = explain.contributions(self.tree, self.sample)
        base = contrib.sum(axis=1) - self.tree.predict_proba(self.sample)[:, 1]
        np.testing.assert_allclose(base, base.iloc[0], atol=1e-8)
        self.check_one_url(self.tree)

    def test_model_without_coefficients_is_rejected(self):
        with self.assertRaises(TypeError):
            explain.linear_contributions(object(), self.sample)


if __name__ == "__main__":
    unittest.main()
