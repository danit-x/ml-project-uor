"""Read-only verification of the Data + Logistic Regression evidence.

Owner: Madushanka D.M.C (dataset inspection, cleaning, URL grouping and split,
Logistic Regression). Run from the repository root:

    python docs/individual_contributions/verify_data_lr_evidence.py

It recomputes every number quoted in data_lr_evidence.md from the raw CSV,
the saved model (saved_models/logistic_regression_url_engineered.joblib) and
the stored report CSVs. It fits no model and changes no dataset, model or
report. The only file it writes is data_lr_evidence.json next to this script.
Runtime was about 7 minutes on the development laptop (8 GB RAM); the grouped
split and the near-duplicate pair report take most of it.

The JSON deliberately contains no held-out phishing URL strings (see the
note on reports/risk_scores.csv in .gitignore).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score, roc_auc_score)

from src import config, data, features  # noqa: E402

OUT = Path(__file__).with_name("data_lr_evidence.json")
COUNT_COLS = ["NoOfLettersInURL", "NoOfDegitsInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
              "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL"]
PREFIX = re.compile(r"^(https?://)?(www\.)?", re.IGNORECASE)


def _py(obj):
    """JSON-safe copy (numpy scalars and arrays to Python types)."""
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def inspect_raw(raw: pd.DataFrame) -> dict:
    dups = data.duplicate_url_report(raw)
    repeated_rows = raw[raw["URL"].duplicated(keep=False)]
    numeric = raw.select_dtypes(include="number").columns
    return {
        "source": "data.load_raw() -> pandas.read_csv(config.RAW_FILE)",
        "rows": len(raw), "columns": raw.shape[1],
        "dtype_counts": raw.dtypes.astype(str).value_counts().to_dict(),
        "text_columns": config.TEXT_COLUMNS,
        "numeric_columns_incl_target": len(numeric),
        "original_numeric_features": len(data.get_original_features(raw)),
        "url_feature_group": len(features.URL_FEATURES),
        "page_feature_group": len(features.PAGE_FEATURES),
        "missing_values_total": int(raw.isna().sum().sum()),
        "missing_target": int(raw[config.TARGET].isna().sum()),
        "raw_label_counts": {"0 (phishing)": int((raw[config.TARGET] == 0).sum()),
                             "1 (legitimate)": int((raw[config.TARGET] == 1).sum())},
        "fully_identical_rows": int(raw.duplicated().sum()),
        "rows_whose_url_appeared_earlier": int(raw["URL"].duplicated().sum()),
        "repeated_urls": len(dups),
        "repeated_url_group_sizes": dups["n_rows"].value_counts().to_dict(),
        "repeated_urls_with_label_disagreement": int((dups["n_labels"] > 1).sum()),
        "repeated_urls_with_differing_features": int((dups["n_features_differing"] > 0).sum()),
        "min_features_differing_per_pair": int(dups["n_features_differing"].min()),
        "pairs_where_URLLength_differs": int(dups["features_differing"].map(lambda f: "URLLength" in f).sum()),
        "raw_labels_of_repeated_rows": repeated_rows[config.TARGET].value_counts().to_dict(),
        "most_frequent_differing_features": dups["features_differing"].explode().value_counts().head(8).to_dict(),
    }


def verify_cleaning(raw: pd.DataFrame) -> tuple:
    snapshot = raw.copy(deep=True)
    df = data.clean(raw)
    expected_keep_first = raw[~raw["URL"].duplicated(keep="first")].reset_index(drop=True)
    y = data.get_target(df)
    mapping = pd.crosstab(df[config.TARGET], y)
    out = {
        "functions": "data.clean() -> data.check_target(); data.get_target() called separately",
        "input_unchanged": bool(raw.equals(snapshot)),
        "rows_before": len(raw), "rows_after": len(df), "rows_removed": len(raw) - len(df),
        "output_equals_keep_first_rows": bool(df.equals(expected_keep_first)),
        "index_is_0_to_n_minus_1": bool(df.index.equals(pd.RangeIndex(len(df)))),
        "raw_label_values_after_clean": sorted(df[config.TARGET].unique().tolist()),
        "missing_target_after_clean": int(df[config.TARGET].isna().sum()),
        "raw_label_counts_after_clean": {"0 (phishing)": int((df[config.TARGET] == 0).sum()),
                                         "1 (legitimate)": int((df[config.TARGET] == 1).sum())},
        "target_counts_after_get_target": {"1 (phishing)": int(y.sum()), "0 (legitimate)": int((y == 0).sum())},
        "label_mapping_raw_to_target": {f"raw {r} -> {c}": int(mapping.loc[r, c])
                                        for r in mapping.index for c in mapping.columns if mapping.loc[r, c]},
    }
    return df, out


def verify_grouping(df: pd.DataFrame) -> tuple:
    groups = data.group_ids(df)
    sizes = groups.value_counts()
    conflicts = data.conflicting_label_groups(df)
    train_idx, test_idx = data.split_index(df)
    y = data.get_target(df)
    shared = set(groups.loc[train_idx]) & set(groups.loc[test_idx])
    out = {
        "functions": "data.url_group_key / url_group_keys / group_ids / conflicting_label_groups / split_index / split",
        "rows": len(df), "url_groups": int(groups.nunique()),
        "groups_with_more_than_one_row": int((sizes > 1).sum()),
        "rows_in_multi_row_groups": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()),
        "conflicting_label_groups": int(conflicts["url_group_key"].nunique()),
        "rows_in_conflicting_groups": len(conflicts),
        "train_rows": len(train_idx), "test_rows": len(test_idx),
        "test_share": round(len(test_idx) / len(df), 4),
        "phishing_share_train": round(float(y.loc[train_idx].mean()), 4),
        "phishing_share_test": round(float(y.loc[test_idx].mean()), 4),
        "groups_in_both_train_and_test": len(shared),
        "conflict_groups_split_across_sides": int(sum(
            len({k in set(test_idx) for k in df.index[data.url_group_keys(df) == key]}) > 1
            for key in conflicts["url_group_key"].unique())),
    }
    # Historical near-duplicate report (broader key: lower-case whole URL, strip trailing "/").
    pairs = data.near_duplicate_url_pairs(df)
    keys = data.url_group_keys(df)
    in_test = pd.Series(df.index.isin(test_idx), index=df.index)
    same_key = keys.loc[pairs["row_a"]].to_numpy() == keys.loc[pairs["row_b"]].to_numpy()
    crosses = in_test.loc[pairs["row_a"]].to_numpy() != in_test.loc[pairs["row_b"]].to_numpy()
    exceptions = pairs[~same_key]
    out["historical_near_duplicate_pairs"] = {
        "function": "data.near_duplicate_url_pairs (reporting key, not the split key)",
        "pairs": len(pairs),
        "pairs_with_conflicting_labels": int(pairs["labels_conflict"].sum()),
        "pairs_differing_by_case": int(pairs["differs_by_case"].sum()),
        "pairs_differing_by_trailing_slash": int(pairs["differs_by_trailing_slash"].sum()),
        "pairs_sharing_final_group_key": int(same_key.sum()),
        "pairs_with_different_group_keys": int((~same_key).sum()),
        "pairs_crossing_actual_split": int(crosses.sum()),
        "exceptions_crossing_split": int(crosses[~same_key].sum()),
        # Why the keys differ (no URL strings stored): where the extra "/" sits.
        "exception_reasons": [
            "slash difference inside query or fragment" if re.search(r"[?#]", a) else "other"
            for a in exceptions["url_a"]
        ],
        "exception_both_on_test_side": [bool(in_test.loc[a]) for a in exceptions["row_a"]],
    }
    return groups, train_idx, test_idx, out


def url_similarity_descriptive(df: pd.DataFrame, train_idx) -> dict:
    """Grouped training rows only; descriptive statistics, no model is fitted."""
    usi = df.loc[train_idx, "URLSimilarityIndex"]
    y = data.get_target(df).loc[train_idx]
    auc = roc_auc_score(y, usi)
    original = data.get_original_features(df)
    single = {c: max(a, 1 - a) for c in original for a in [roc_auc_score(y, df.loc[train_idx, c])]}
    top = sorted(single.items(), key=lambda kv: -kv[1])[:5]
    return {
        "scope": "grouped training split (188,297 rows); descriptive only, no fitting",
        "single_feature_auc_direction_free": max(auc, 1 - auc),
        "rank_among_50_original_features": 1 + sum(v > max(auc, 1 - auc) for v in single.values()),
        "top5_single_feature_auc": {k: round(v, 4) for k, v in top},
        "share_equal_100_legitimate": float((usi[y == 0] == 100).mean()),
        "share_equal_100_phishing": float((usi[y == 1] == 100).mean()),
    }


def official_results() -> dict:
    tune = pd.read_csv(config.RESULTS_DIR / "tuning" / "lr_followup_search.csv")
    chosen = tune.loc[tune["chosen"]].iloc[0]
    folds = pd.read_csv(config.RESULTS_DIR / "tuning" / "lr_followup_folds.csv")
    cv = pd.read_csv(config.RESULTS_DIR / "cv_results.csv")
    cv_lr = cv[(cv["model"] == "Logistic Regression") & (cv["feature_set"] == "url_engineered")].iloc[0]
    official = pd.read_csv(config.RESULTS_DIR / "official_comparison.csv")
    off_lr = official[official["model"] == "Logistic Regression"].iloc[0]
    res = pd.read_csv(config.RESULTS_DIR / "results.csv")
    res_lr = res[(res["model"] == "Logistic Regression") & (res["feature_set"] == "url_engineered")].iloc[0]
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    # Tuning folds vs the 100 % learning-curve fits (same pipeline as main.py's grouped CV).
    t = folds[folds["C"] == chosen["C"]].set_index("fold")
    lc = pd.read_csv(config.RESULTS_DIR / "learning_curves_folds.csv")
    lc_lr = lc[lc["model"] == "Logistic Regression"]
    full = lc_lr[lc_lr["train_size"] == 1.0].set_index("fold")
    per_fold = pd.DataFrame({"tuning_f1": t["f1"], "official_pipeline_f1": full["valid_f1"],
                             "tuning_auc": t["roc_auc"], "official_pipeline_auc": full["valid_roc_auc"]})
    dropped = lc_lr[lc_lr["dropped_vs_frozen"].notna()]
    return {
        "tuning": {
            "source": "reports/tuning/lr_followup_search.csv (+ lr_followup_folds.csv)",
            "chosen": {"penalty": chosen["penalty"], "solver": chosen["solver"], "C": chosen["C"]},
            "n_fits": len(folds), "n_fits_converged": int(folds["converged"].sum()),
            "max_n_iter": int(folds["n_iter"].max()),
            **{f"{m}_mean": chosen[f"{m}_mean"] for m in metrics},
            "f1_std": chosen["f1_std"], "f1_se": chosen["f1_se"],
            "one_se_threshold": chosen["f1_mean"] - chosen["f1_se"],
            "C300_f1_mean": float(tune.loc[tune["C"] == 300, "f1_mean"].iloc[0]),
            "f1_by_C": tune.set_index("C")["f1_mean"].sort_index().round(5).to_dict(),
        },
        "official_grouped_cv": {
            "source": "reports/cv_results.csv (= cv_* columns of reports/official_comparison.csv)",
            **{f"{m}_mean": cv_lr[f"{m}_mean"] for m in metrics},
            **{f"{m}_std": cv_lr[f"{m}_std"] for m in metrics},
            "official_comparison_matches": bool(all(
                np.isclose(off_lr[f"cv_{m}_mean"], cv_lr[f"{m}_mean"]) for m in metrics)),
        },
        "tuning_vs_official_cv_per_fold": {
            "source": "reports/tuning/lr_followup_folds.csv vs reports/learning_curves_folds.csv (train_size 1.0)",
            "table": per_fold.round(7).reset_index().to_dict(orient="records"),
            "mean_auc_official_pipeline": float(full["valid_roc_auc"].mean()),
        },
        "held_out_test": {
            "source": "reports/results.csv (url_engineered, Logistic Regression)",
            **{m: res_lr[m] for m in metrics + ["brier", "tn", "fp", "fn", "tp", "n_features", "protocol"]},
        },
        "learning_curve_subsets_without_NoOfLettersInURL": {
            "source": "reports/learning_curves_folds.csv (dropped_vs_frozen not empty)",
            "fits": dropped[["train_size", "fold", "valid_f1", "dropped_vs_frozen"]].to_dict(orient="records"),
            "all_dropped_column_is_NoOfLettersInURL": bool((dropped["dropped_vs_frozen"] == "NoOfLettersInURL").all()),
            "other_lr_fits_min_valid_f1": float(lc_lr.loc[lc_lr["dropped_vs_frozen"].isna(), "valid_f1"].min()),
        },
    }


def verify_saved_model(df: pd.DataFrame, train_idx, test_idx) -> dict:
    model = joblib.load(config.MODELS_DIR / "logistic_regression_url_engineered.joblib")
    manifest = json.loads((config.MODELS_DIR / "manifest.json").read_text())
    cols = list(model.feature_names_in_)
    df_feat = features.add_features(df)
    rebuilt = features.build_feature_sets(df_feat.loc[train_idx])["url_engineered"]
    scaler, lr = model[0], model[-1]
    X_train = df_feat.loc[train_idx, cols]
    X_test = df_feat.loc[test_idx, cols]
    y_test = data.get_target(df).loc[test_idx]

    coef = lr.coef_[0]
    raw_coef = coef / scaler.scale_
    raw_intercept = lr.intercept_[0] - float(np.sum(coef * scaler.mean_ / scaler.scale_))
    table = pd.DataFrame({"feature": cols, "standardised_coef": coef, "raw_unit_coef": raw_coef,
                          "train_mean": scaler.mean_, "train_std": scaler.scale_})
    table["rank_abs_standardised"] = table["standardised_coef"].abs().rank(ascending=False).astype(int)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    bare = data.bare_homepage_mask(df.loc[test_idx, "URL"]).to_numpy()
    fn_mask = (y_test.to_numpy() == 1) & (pred == 0)
    bare_phish = bare & (y_test.to_numpy() == 1)

    # URL-prefix residual on all cleaned rows.
    resid = df["URLLength"] - df[COUNT_COLS].sum(axis=1)
    prefix_len = df["URL"].astype(str).map(lambda u: len(PREFIX.match(u).group()))
    y_all = data.get_target(df)
    ratio_rebuilt = (df["NoOfLettersInURL"] / df["URLLength"]).round(3)

    return {
        "source": "saved_models/logistic_regression_url_engineered.joblib (+ manifest.json)",
        "pipeline_steps": [type(s).__name__ for s in model],
        "lr_params": {k: lr.get_params()[k] for k in ("C", "l1_ratio", "solver", "max_iter",
                                                       "random_state", "class_weight", "tol")},
        "n_iter": int(np.max(lr.n_iter_)),
        "manifest_written": manifest["written"], "manifest_sample": manifest["sample"],
        "columns_equal_manifest": cols == manifest["feature_sets"]["url_engineered"],
        "columns_equal_rebuilt_on_training_rows": cols == rebuilt,
        "scaler_mean_equals_training_rows_mean": bool(np.allclose(scaler.mean_, X_train.mean().to_numpy())),
        "scaler_mean_differs_from_all_rows_mean": bool(not np.allclose(
            scaler.mean_, df_feat[cols].mean().to_numpy())),
        "intercept_standardised": float(lr.intercept_[0]), "intercept_raw_units": raw_intercept,
        "coefficients": table.round(6).to_dict(orient="records"),
        "corr_URLLength_NoOfLettersInURL_train": float(X_train["URLLength"].corr(X_train["NoOfLettersInURL"])),
        "letter_ratio_equals_letters_over_length_share": float(
            (np.abs(df["LetterRatioInURL"] - ratio_rebuilt) <= 0.0015).mean()),
        "prefix_residual": {
            "definition": "R = URLLength - (letters + digits + '=' + '?' + '&' + other special chars)",
            "prefix_definition": "length of the leading 'http(s)://' plus an optional 'www.' (any case)",
            "share_R_equals_prefix_len_all_clean_rows": float((resid == prefix_len).mean()),
            "rows_R_equals_prefix_len": int((resid == prefix_len).sum()), "rows": len(df),
            "share_R_eq_12_legitimate": float((resid[y_all == 0] == 12).mean()),
            "share_R_eq_12_phishing": float((resid[y_all == 1] == 12).mean()),
        },
        "held_out_recomputed": {
            "rows": len(y_test), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba), "brier": brier_score_loss(y_test, proba),
            "false_negatives_bare_https_www_homepage": int((fn_mask & bare).sum()),
            "bare_homepage_phishing_rows": int(bare_phish.sum()),
            "bare_homepage_phishing_detected": int((bare_phish & (pred == 1)).sum()),
            "bare_homepage_legitimate_share": float(bare[y_test.to_numpy() == 0].mean()),
        },
    }


def main():
    raw = data.load_raw()
    evidence = {"inspection": inspect_raw(raw)}
    df, evidence["cleaning"] = verify_cleaning(raw)
    _, train_idx, test_idx, evidence["grouping_and_split"] = verify_grouping(df)
    evidence["url_similarity_index_grouped_descriptive"] = url_similarity_descriptive(df, train_idx)
    evidence["results"] = official_results()
    evidence["saved_model"] = verify_saved_model(df, train_idx, test_idx)
    OUT.write_text(json.dumps(_py(evidence), indent=1, default=str), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
