"""Logistic Regression pipeline, frozen configuration and selection rules (src/models/logreg.py).

Owner: Madushanka D.M.C. Complements tests/test_integration.LogRegConfigTest,
which checks that build() uses the BEST_* constants and runs a small search.
"""
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src import config
from src.models import logreg


def _per_fold(cands):
    """Synthetic grouped_search() output: {C: (fold F1 list, converged)}."""
    rows = []
    for C, (f1s, conv) in cands.items():
        for k, f1 in enumerate(f1s):
            rows.append({"penalty": "l2", "solver": "lbfgs", "C": C, "fold": k, "fit_ok": True,
                         "converged": conv, "n_iter": 10, "convergence_warnings": int(not conv),
                         "n_nonzero_coef": 3, "fit_seconds": 0.1, "accuracy": f1, "precision": f1,
                         "recall": f1, "f1": f1, "roc_auc": f1})
    return pd.DataFrame(rows)


class PipelineTest(unittest.TestCase):
    def test_scaler_then_logistic_regression(self):
        model = logreg.build()
        self.assertEqual(len(model.steps), 2)
        self.assertIsInstance(model[0], StandardScaler)
        self.assertIsInstance(model[-1], LogisticRegression)

    def test_official_frozen_values(self):
        # The selected configuration (lr_followup round 2, one-SE rule), as literals,
        # so a silent edit of a BEST_* constant fails here.
        lr = logreg.build()[-1]
        self.assertEqual(lr.C, 1000.0)
        self.assertEqual(lr.l1_ratio, 0.0)           # L2 (sklearn 1.9: penalty is set via l1_ratio)
        self.assertEqual(lr.solver, "lbfgs")
        self.assertEqual(lr.max_iter, 1000)
        self.assertEqual(lr.random_state, config.RANDOM_STATE)
        self.assertEqual(config.RANDOM_STATE, 42)
        self.assertIsNone(lr.class_weight)

    def test_build_returns_unfitted_independent_models(self):
        a, b = logreg.build(), logreg.build()
        self.assertIsNot(a, b)
        self.assertFalse(hasattr(a[-1], "coef_"))

    def test_scaler_fitted_on_training_rows_only(self):
        rng = np.random.RandomState(0)
        X_train = pd.DataFrame({"f1": rng.normal(0, 1, 200), "f2": rng.normal(5, 2, 200)})
        y_train = (X_train["f1"] + 0.3 * rng.normal(size=200) > 0).astype(int)
        X_test = X_train + 100.0                     # very different rows; must not affect the scaler
        model = logreg.train(X_train, y_train)
        np.testing.assert_allclose(model[0].mean_, X_train.mean().to_numpy())
        model.predict(X_test)
        np.testing.assert_allclose(model[0].mean_, X_train.mean().to_numpy())


class ConvergenceRecordTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(1)
        self.X = rng.normal(size=(120, 3))
        self.y = (self.X[:, 0] + 0.5 * rng.normal(size=120) > 0).astype(int)
        self.fit_idx, self.val_idx = np.arange(90), np.arange(90, 120)
        self.cand = {"penalty": "l2", "solver": "lbfgs", "l1_ratio": 0.0, "C": 1.0}

    def test_converged_fit_recorded(self):
        row = logreg._fit_fold(self.cand, 0, self.X, self.y, self.fit_idx, self.val_idx)
        self.assertTrue(row["fit_ok"] and row["converged"])
        self.assertLess(row["n_iter"], logreg.MAX_ITER)
        self.assertEqual(row["convergence_warnings"], 0)

    def test_hitting_max_iter_counts_as_not_converged(self):
        with mock.patch.object(logreg, "MAX_ITER", 1):
            row = logreg._fit_fold(self.cand, 0, self.X, self.y, self.fit_idx, self.val_idx)
        self.assertTrue(row["fit_ok"])
        self.assertFalse(row["converged"])

    def test_failed_fit_recorded_not_raised(self):
        y_one_class = np.zeros_like(self.y)
        row = logreg._fit_fold(self.cand, 0, self.X, y_one_class, self.fit_idx, self.val_idx)
        self.assertFalse(row["fit_ok"])
        self.assertFalse(row["converged"])
        self.assertTrue(row["error"])


class OneStandardErrorTest(unittest.TestCase):
    def test_smaller_c_within_one_se_is_chosen(self):
        best = [0.95, 0.97, 0.96, 0.98, 0.94]                 # mean 0.96, SE ~0.00707
        near = [f - 0.005 for f in best]                       # mean 0.955: inside one SE
        far = [f - 0.02 for f in best]                         # mean 0.94: outside
        table, chosen, top = logreg.select_one_se(_per_fold({1.0: (far, True), 10.0: (near, True),
                                                             100.0: (best, True)}))
        self.assertEqual(top["C"], 100.0)
        self.assertEqual(chosen["C"], 10.0)
        se = np.std(best, ddof=1) / np.sqrt(len(best))
        self.assertAlmostEqual(top["f1_se"], se)
        flags = table.set_index("C")["within_1se_of_best"]
        self.assertEqual((flags[1.0], flags[10.0], flags[100.0]), (False, True, True))
        self.assertEqual(int(table["chosen"].sum()), 1)

    def test_best_chosen_when_no_smaller_c_is_close(self):
        # The official situation: C = 300 missed the threshold, so C = 1000 (the best) was chosen.
        best = [0.9969, 0.9970, 0.9968, 0.9967, 0.9963]
        lower = [f - 0.0002 for f in best]
        _, chosen, top = logreg.select_one_se(_per_fold({300.0: (lower, True), 1000.0: (best, True)}))
        self.assertEqual((chosen["C"], top["C"]), (1000.0, 1000.0))

    def test_missing_fold_makes_candidate_invalid(self):
        per_fold = _per_fold({1.0: ([0.9] * 5, True), 10.0: ([0.99] * 5, True)})
        per_fold = per_fold.drop(per_fold.index[(per_fold["C"] == 10.0) & (per_fold["fold"] == 4)])
        table, chosen, _ = logreg.select_one_se(per_fold)
        self.assertFalse(table.set_index("C").loc[10.0, "valid"])
        self.assertEqual(chosen["C"], 1.0)

    def test_no_valid_candidate(self):
        table, chosen, best = logreg.select_one_se(_per_fold({1.0: ([0.9] * 5, False)}))
        self.assertIsNone(chosen)
        self.assertIsNone(best)
        self.assertFalse(table["chosen"].any())

    def test_stored_search_selects_frozen_c(self):
        """Re-apply the rule to the stored full-data folds (read only; skipped without them)."""
        path = config.RESULTS_DIR / "tuning" / "lr_followup_folds.csv"
        if not path.exists():
            self.skipTest("reports/tuning/lr_followup_folds.csv not present")
        table, chosen, best = logreg.select_one_se(pd.read_csv(path))
        self.assertEqual(chosen["C"], logreg.BEST_C)
        self.assertEqual(chosen["solver"], logreg.BEST_SOLVER)
        self.assertTrue(table["valid"].all())
        self.assertEqual(int(table["within_1se_of_best"].sum()), 1)


if __name__ == "__main__":
    unittest.main()
