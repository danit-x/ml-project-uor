"""Small, reproducible tests of the SVM and the Member 4 selection protocol."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src import config, data, evaluate, features
from src.models import svm
from tests.helpers import synthetic_df


class SVMTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = features.add_features(synthetic_df(n_unique=160, seed=config.RANDOM_STATE))
        cls.y = data.get_target(df)
        df["URLLength"] = df["URLLength"] + 4 * cls.y
        cls.X = df[features.candidate_columns()]
        cls.groups = data.group_ids(df)
        cls.folds = evaluate.cv_folds(cls.X, cls.y, cls.groups)

    def test_configuration(self):
        model = svm.build()
        self.assertIsInstance(model, CalibratedClassifierCV)
        self.assertEqual((model.method, model.cv), ("sigmoid", 3))
        scaler, classifier = [step for _, step in model.estimator.steps]
        self.assertIsInstance(scaler, StandardScaler)
        self.assertIsInstance(classifier, LinearSVC)
        self.assertEqual((classifier.dual, classifier.random_state), (False, config.RANDOM_STATE))
        self.assertEqual(classifier.class_weight, svm.BEST_CLASS_WEIGHT)

    def test_configured_c_matches_measured_winner(self):
        summary = pd.read_csv(config.RESULTS_DIR / "member4" / "svm_tuning_summary.csv")
        winner = summary.sort_values(["f1_mean", "C"], ascending=[False, True]).iloc[0]
        self.assertEqual(svm.build().estimator[-1].C, winner.C)
        self.assertEqual(svm.BEST_C, winner.C)
        self.assertEqual(svm.configured(C=2.5).estimator[-1].C, 2.5)

    def test_predictions_and_probabilities(self):
        fit, valid = self.folds[0]
        col = ["URLLength"]
        model = svm.train(self.X.iloc[fit][col], self.y.iloc[fit])
        pred = model.predict(self.X.iloc[valid][col])
        prob = model.predict_proba(self.X.iloc[valid][col])
        self.assertEqual(prob.shape, (len(valid), 2))
        self.assertTrue(np.isfinite(prob).all())
        self.assertTrue(((0 <= prob) & (prob <= 1)).all())
        np.testing.assert_allclose(prob.sum(axis=1), 1)
        np.testing.assert_array_equal(model.classes_, [0, 1])
        np.testing.assert_array_equal(pred, model.classes_[prob.argmax(axis=1)])
        self.assertEqual(set(pred), {0, 1})

    def test_five_disjoint_group_folds_cover_every_validation_row_once(self):
        self.assertTrue(self.groups.duplicated().any())
        self.assertEqual(len(self.folds), config.CV_FOLDS)
        for fit, valid in self.folds:
            self.assertTrue(set(self.groups.iloc[fit]).isdisjoint(self.groups.iloc[valid]))
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in self.folds])),
                                      np.arange(len(self.X)))

    def test_tuning_refits_selector_and_scores_every_candidate(self):
        X = self.X.copy()
        col = "url_query_field_count"
        X[col] = 0
        valid = self.folds[0][1]
        X.loc[X.index[valid], col] = np.arange(len(valid))
        results = pd.DataFrame(svm.grouped_scores(X, self.y, self.groups.iloc[::-1], candidates=[1, 10]))
        self.assertEqual(len(results), 2 * config.CV_FOLDS)
        self.assertTrue((results.fit_rows + results.validation_rows == len(X)).all())
        self.assertTrue(results.loc[results.fold == 0, "selected_columns"].map(
            lambda names: col not in names.split("|")).all())
        self.assertTrue(results.loc[results.fold != 0, "selected_columns"].map(
            lambda names: col in names.split("|")).all())
        for fold, (fit, valid) in enumerate(self.folds):
            cols = features.build_feature_sets(X.iloc[fit])[features.PRIMARY_FEATURE_SET]
            est = svm.configured(C=1).fit(X.iloc[fit][cols], self.y.iloc[fit])
            expected = evaluate.evaluate(est, X.iloc[valid][cols], self.y.iloc[valid])
            actual = results[(results.C == 1) & (results.fold == fold)].iloc[0]
            for metric, value in expected.items():
                self.assertAlmostEqual(actual[metric], value)
        summary = svm.summarize_scores(results)
        self.assertEqual(summary.iloc[0].f1_mean, summary.f1_mean.max())

    def test_official_tuning_requires_groups(self):
        with self.assertRaisesRegex(ValueError, "URL groups"):
            list(svm.grouped_scores(self.X, self.y, None))

    def test_fit_records_calibration_estimator_convergence_warnings(self):
        model = svm.configured(C=10).set_params(estimator__linearsvc__max_iter=1)
        fitted, count = svm.fit_with_warnings(model, self.X[["URLLength"]], self.y)
        self.assertGreater(count, 0)
        self.assertEqual(len(fitted.calibrated_classifiers_), 3)

    def test_grid_search_agrees_with_per_fold_evidence(self):
        grid = {"estimator__linearsvc__C": [1, 10]}
        with patch.object(svm, "PARAM_GRID", grid):
            search = svm.tune(self.X, self.y, groups=self.groups)
        scored = pd.DataFrame(svm.grouped_scores(self.X, self.y, self.groups, candidates=[1, 10]))
        summary = svm.summarize_scores(scored).set_index("C")
        for i, C in enumerate(grid["estimator__linearsvc__C"]):
            for metric in evaluate.CV_METRICS:
                self.assertAlmostEqual(search.cv_results_[f"mean_test_{metric}"][i], summary.loc[C, f"{metric}_mean"])
        self.assertEqual(search.best_estimator_.steps[-1][1].estimator[-1].C, summary.index[0])

    def test_selection_rule_and_incomplete_results(self):
        rows = []
        for C, f1 in ((10, 0.8), (1, 0.8), (0.1, 0.7)):
            for k in range(config.CV_FOLDS):
                rows.append(dict(C=C, fold=k, feature_set="url_engineered", convergence_warnings=0,
                                 **dict.fromkeys(evaluate.CV_METRICS, f1)))
        scores = pd.DataFrame(rows)
        result = svm.summarize_scores(scores)
        self.assertEqual(result.loc[result.selected, "C"].tolist(), [1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            svm.summarize_scores(scores.iloc[:-1])
