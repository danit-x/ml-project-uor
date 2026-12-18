"""Bounded RF grid search in tune_models.py (parts rf_subset and rf_full): rule, resume, budget."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import tune_models
from src import evaluate
from src.models import forest

GRID = {"max_depth": [3, None], "min_samples_leaf": [1], "max_features": [0.5, "sqrt"]}


class RFGridSearchTest(unittest.TestCase):
    def setUp(self):
        """600 synthetic rows, 3 grouped folds, output into a temp folder."""
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)
        patcher = mock.patch.object(tune_models, "OUT_DIR", self.out)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)
        rng = np.random.RandomState(0)
        self.X = pd.DataFrame(rng.normal(size=(600, 6)), columns=[f"f{i}" for i in range(6)])
        self.y = pd.Series((self.X["f0"] + 0.5 * rng.normal(size=600) > 0).astype(int))
        groups = pd.Series(np.arange(600) // 2)
        self.folds = list(evaluate.cv_splitter(grouped=True).split(self.X, self.y, groups))[:3]

    def search(self, budget=1e9, resume=False):
        return tune_models._rf_grid_search(self.X, self.y, self.folds, GRID, 5, "t", None,
                                           budget, resume=resume)

    def test_full_grid_values(self):
        self.assertEqual(forest.FULL_PARAM_GRID, {
            "max_depth": [20, 30, None], "min_samples_leaf": [1], "max_features": [0.5, "sqrt"]})

    def test_rf_value_maps_csv_values_back(self):
        self.assertIsNone(tune_models._rf_value(np.nan))
        self.assertEqual(tune_models._rf_value(20.0), 20)
        self.assertIsInstance(tune_models._rf_value(20.0), int)
        self.assertEqual(tune_models._rf_value("0.5"), 0.5)
        self.assertEqual(tune_models._rf_value("sqrt"), "sqrt")

    def test_one_se_choice(self):
        table, summary = self.search()
        self.assertEqual(len(table), 4)
        self.assertEqual(table["chosen"].sum(), 1)
        chosen = table[table["chosen"]].iloc[0]
        self.assertTrue(chosen["within_1se_of_best"])
        self.assertEqual(chosen["leaves_per_tree_mean"],
                         table[table["within_1se_of_best"]]["leaves_per_tree_mean"].min())
        self.assertIs(summary["complete"], True)
        self.assertTrue((self.out / "t.csv").exists())

    def test_resume_skips_finished_candidates(self):
        self.search()
        partial = pd.read_csv(self.out / "t_partial.csv")
        keep = partial[partial["max_depth"].isna() & (partial["max_features"].astype(str) == "0.5")]
        self.assertEqual(len(keep), 1)
        keep.to_csv(self.out / "t_partial.csv", index=False)

        real = tune_models.cross_validate
        with mock.patch.object(tune_models, "cross_validate", side_effect=real) as cv:
            table, summary = self.search(resume=True)
        self.assertEqual(cv.call_count, 3 * len(self.folds))  # 3 new candidates, one call per fold
        self.assertEqual(len(table), 4)
        self.assertEqual(summary["n_candidates_resumed"], 1)
        self.assertEqual(len(pd.read_csv(self.out / "t_partial.csv")), 4)
        for d in (summary["best"]["max_depth"], summary["one_se_choice"]["max_depth"]):
            self.assertTrue(d is None or isinstance(d, int))

    def test_time_budget_keeps_partial_and_flags_incomplete(self):
        self.search()
        pd.read_csv(self.out / "t_partial.csv").head(1).to_csv(self.out / "t_partial.csv", index=False)
        table, summary = self.search(budget=0, resume=True)
        self.assertIs(summary["complete"], False)
        self.assertEqual(summary["n_candidates_done"], 1)
        self.assertEqual(len(table), 1)


if __name__ == "__main__":
    unittest.main()
