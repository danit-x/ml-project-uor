"""Linear SVM for URLSentra phishing classification (section 4.9).

Owner: Dharmasiri S.O.R.  In the processed target, 1 = phishing.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .. import config, evaluate, features

# Full grouped training CV on url_engineered, see reports/member4/svm_tuning_summary.csv.
BEST_C = 100.0
BEST_CLASS_WEIGHT = None
REFIT_METRIC = "f1"
C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
SELECTION_RULE = "Maximize unrounded mean phishing F1 across five grouped training folds; exact ties choose smaller C."
PARAM_GRID = {
    "estimator__linearsvc__C": list(C_VALUES),
}


def configured(C=BEST_C, class_weight=BEST_CLASS_WEIGHT):
    """Unfitted calibrated linear SVM.

    StandardScaler is INSIDE CalibratedClassifierCV to ensure each internal
    calibration fold fits its own scaler, not a scaler on the entire dataset.
    Calibration provides predict_proba() for common evaluation and risk scores.
    """
    estimator = make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=C,
            class_weight=class_weight,
            dual=False,
            max_iter=5000,
            tol=1e-3,
            random_state=config.RANDOM_STATE,
        ),
    )
    return CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)


def build():
    """Unfitted estimator for main.py; parameters remain fixed/reproducible."""
    return configured(C=BEST_C, class_weight=BEST_CLASS_WEIGHT)


def train(X, y):
    """Fit the configured estimator; support predict() and predict_proba()."""
    return build().fit(X, y)


def tune(X_train, y_train, n_jobs=1, groups=None):
    """GridSearchCV interface for training rows. Pass candidates and URL groups.

    With all candidate columns, refit the primary selector inside every fold.
    Historical callers can still supply a preselected frame. Omitting groups
    invokes the shared legacy warning. The ascending C grid makes sklearn's
    first-maximum tie handling agree with the official selection rule.
    """
    model = build()
    grid = PARAM_GRID
    if isinstance(X_train, pd.DataFrame) and set(features.candidate_columns()).issubset(X_train.columns):
        model = make_pipeline(features.FeatureSetSelector(), model)
        grid = {f"calibratedclassifiercv__{key}": values for key, values in grid.items()}
    search = GridSearchCV(
        model,
        param_grid=grid,
        scoring=evaluate.CV_METRICS,
        refit=REFIT_METRIC,
        cv=evaluate.cv_folds(X_train, y_train, groups),
        n_jobs=n_jobs,
        error_score="raise",
    )
    return search.fit(X_train, y_train)


def tuning_table(search):
    """Return measured training CV scores, sorted by phishing-class mean F1."""
    frame = pd.DataFrame(search.cv_results_)
    scores = [f"{stat}_test_{metric}" for metric in evaluate.CV_METRICS for stat in ("mean", "std")]
    columns = ["params", *scores, "mean_fit_time"]
    return frame.sort_values("rank_test_f1", kind="stable")[columns].reset_index(drop=True)


def fit_with_warnings(estimator, X, y):
    """Fit one calibrated SVM and count solver warnings for this fit."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = estimator.fit(X, y)
    count = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    for w in caught:
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn(w.message, stacklevel=2)
    return model, count


def grouped_scores(X, y, groups, feature_set=features.PRIMARY_FEATURE_SET, candidates=C_VALUES):
    """Score a C grid on official training folds, retaining each fit's warnings and columns.

    X contains raw candidate columns. The unsupervised selector is shared across
    C values only within a fold. Scaling and sigmoid calibration are fitted anew.
    """
    if groups is None or not X.index.equals(y.index):
        raise ValueError("Provide URL groups and training labels in X row order")
    groups = pd.Series(groups, index=X.index)
    for fold, (fit, valid) in enumerate(evaluate.cv_folds(X, y, groups)):
        if set(groups.iloc[fit]) & set(groups.iloc[valid]):
            raise ValueError("URL group crosses a validation fold")
        selector = features.FeatureSetSelector(feature_set).fit(X.iloc[fit])
        X_fit = selector.transform(X.iloc[fit])
        X_valid = selector.transform(X.iloc[valid])
        for C in candidates:
            model, count = fit_with_warnings(configured(C=C), X_fit, y.iloc[fit])
            yield dict(feature_set=feature_set, C=C, fold=fold,
                       fit_rows=len(fit), validation_rows=len(valid),
                       selected_columns="|".join(selector.columns_),
                       convergence_warnings=count,
                       **evaluate.evaluate(model, X_valid, y.iloc[valid]))


def summarize_scores(scores):
    """Apply the predefined selection rule to complete single-feature-set results."""
    if scores.feature_set.nunique() != 1 or scores.duplicated(["C", "fold"]).any():
        raise ValueError("Expected one feature set and unique (C, fold) results")
    rows = []
    for C, folds in scores.groupby("C"):
        if set(folds.fold) != set(range(config.CV_FOLDS)):
            raise ValueError("Incomplete grouped CV")
        row = dict(C=C, convergence_warnings=int(folds.convergence_warnings.sum()))
        for metric in evaluate.CV_METRICS:
            values = folds[metric].to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {metric} for C={C}")
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std(ddof=0)
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["f1_mean", "C"], ascending=[False, True])
    summary["selected"] = summary.C.eq(summary.iloc[0].C)
    return summary.reset_index(drop=True)
