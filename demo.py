"""Demonstration: risk score, risk band and explanation for held-out test URLs.

    python demo.py                       # three examples from the held-out test set
    python demo.py --url "<any URL>"     # one URL: a held-out test URL, or any new URL
    python demo.py --n 5 --top 5         # more examples / more features per URL

Needs the models written by `python main.py` (saved_models/, see manifest.json).
The demo uses the same data, cleaning, URL groups and group-aware split as
main.py, so the URLs shown were never used to fit, tune or calibrate a model.

Scope: held-out PhiUSIIL test URLs use the dataset's own feature values. Any
other URL is scored from features computed by src/url_extractor.py, which
reproduces the dataset authors' extractor (match rates in
reports/url_extractor_match.csv). Such scores are labelled: every legitimate
training URL is a bare https://www.<domain> homepage, so the model mostly
measures that format, and the scores say nothing reliable about URLs collected
in a different way (see reports/format_baseline.csv and format_controlled.csv).

Output per URL: calibrated Random Forest risk score (0-1), risk band
(risk.LOW_MAX / risk.HIGH_MIN), predicted class, true label, and the top SHAP
contributions of the forest (positive = pushes towards phishing).
"""
import argparse
import json
import sys

import joblib
import pandas as pd

from src import config, data, explain, features, risk, url_extractor

PRIMARY = features.PRIMARY_FEATURE_SET
OUTSIDE_NOTE = "outside the dataset: score reflects the training data's URL format"


def load_models():
    """(manifest, forest, calibrated forest) from saved_models/, with clear errors."""
    manifest_path = config.MODELS_DIR / "manifest.json"
    forest_path = config.MODELS_DIR / f"random_forest_{PRIMARY}.joblib"
    calibrated_path = config.MODELS_DIR / f"random_forest_calibrated_{PRIMARY}.joblib"
    missing = [p.name for p in (manifest_path, forest_path, calibrated_path) if not p.exists()]
    if missing:
        sys.exit(f"Missing {missing} in {config.MODELS_DIR}. Run `python main.py` first.")
    manifest = json.loads(manifest_path.read_text())
    return manifest, joblib.load(forest_path), joblib.load(calibrated_path)


def test_rows(manifest):
    """Clean data (sampled like the run that saved the models) and its held-out test rows."""
    df = data.load_clean_data()
    sample = manifest.get("sample")
    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=config.RANDOM_STATE).reset_index(drop=True)
    df = features.add_features(df)
    _, test_idx = data.split_index(df)
    if len(test_idx) != manifest["n_test_rows"]:
        sys.exit("The data do not match the run that saved the models; rerun `python main.py`.")
    return df, test_idx


def pick_examples(df, test_idx, scores, n):
    """Clear phishing, clear legitimate, then the most uncertain test URLs (deterministic)."""
    y = data.get_target(df).loc[test_idx]
    s = pd.Series(scores, index=test_idx)
    chosen = [s[y == 1].idxmax(), s[y == 0].idxmin()]
    for i in (s - 0.5).abs().sort_values().index:
        if len(chosen) >= n:
            break
        if i not in chosen:
            chosen.append(i)
    return chosen[:n]


def score_any_url(url, df, test_idx, cols, calibrated, tables):
    """(feature row, risk score, source) for any URL.

    source is "held-out" (a held-out test row: the dataset's own feature values),
    "training" (a dataset row used to fit the models: dataset values, shown for
    reference only) or "outside" (not in the dataset: features from url_extractor).
    """
    url = url_extractor.normalize(url)
    hits = df.index[df["URL"] == url]
    if len(hits):
        idx = hits[0]
        row = df.loc[[idx], cols]
        source = "held-out" if idx in set(test_idx) else "training"
    else:
        row = url_extractor.extract_frame([url], tables, cols)
        source = "outside"
    return row, float(risk.risk_score(calibrated, row)[0]), source


# Models compared in the demo UI, in the order of the official comparison (SVM is
# supplementary). Each value is the saved file stem; the Random Forest entry is the
# calibrated forest, the one main.py serves as the risk score.
COMPARED = {
    "Logistic Regression": f"logistic_regression_{PRIMARY}",
    "Random Forest": f"random_forest_calibrated_{PRIMARY}",
    "Decision Tree": f"decision_tree_{PRIMARY}",
    "SVM": f"svm_{PRIMARY}",
}


def load_context():
    """Everything score_url() needs, loaded once (about a minute on the full data).

    Output: dict with manifest, forest, calibrated, models (COMPARED name -> fitted
    model, files that are missing are left out), df, test_idx, cols, tables.
    Used by app.py (cached) so each URL is then scored in well under a second.
    """
    manifest, forest_model, calibrated = load_models()
    df, test_idx = test_rows(manifest)
    models = {}
    for name, stem in COMPARED.items():
        path = config.MODELS_DIR / f"{stem}.joblib"
        if name == "Random Forest":
            models[name] = calibrated
        elif path.exists():
            models[name] = joblib.load(path)
    return {"manifest": manifest, "forest": forest_model, "calibrated": calibrated, "models": models,
            "df": df, "test_idx": test_idx, "cols": manifest["feature_sets"][PRIMARY],
            "tables": url_extractor.build_tables(df)}


def score_url(url, ctx, top=3, explain_with="Random Forest") -> dict:
    """Risk scores, bands, labels and reasons for one URL, as data (no printing).

    Inputs: the URL as typed, load_context()'s dict, number of reasons, and the
    model whose reasons to return (a key of ctx["models"]).
    Output: dict with url (as scored), changed (normalization changed the input),
    score / band / predicted (the calibrated Random Forest, the served risk score),
    label ("phishing" / "legitimate" / "unknown"), source ("held-out" / "training" /
    "outside"), bare_homepage, models (one dict per model in ctx["models"]: name,
    score, band, predicted; only the Random Forest and the SVM are calibrated) and
    reasons (explain.explain_one table of explain_with: feature, value,
    contribution, pushes_towards; the forest is explained through its uncalibrated
    trees with SHAP, LR and SVM through their linear contributions).
    Raises ValueError for input that is not a URL (url_extractor.normalize).
    """
    scored_as = url_extractor.normalize(url)
    df = ctx["df"]
    row, score, source = score_any_url(scored_as, df, ctx["test_idx"], ctx["cols"],
                                       ctx["calibrated"], ctx["tables"])
    label = "unknown"
    if source != "outside":
        label = "phishing" if data.get_target(df).loc[row.index[0]] == 1 else "legitimate"
    models = []
    for name, model in ctx.get("models", {}).items():
        s = float(model.predict_proba(row)[0, 1])
        models.append({"name": name, "score": s, "band": risk.risk_level(s),
                       "predicted": "phishing" if s >= 0.5 else "legitimate"})
    by_name = {m["name"]: m for m in models}
    if explain_with == "Random Forest" or explain_with not in by_name:
        reasons = explain.explain_one(ctx["forest"], row, score, top=top)
    else:
        reasons = explain.explain_one(ctx["models"][explain_with], row, by_name[explain_with]["score"], top=top)
    return {"url": scored_as, "changed": scored_as != str(url).strip(), "score": score,
            "band": risk.risk_level(score),
            "predicted": "phishing" if score >= 0.5 else "legitimate",
            "label": label, "source": source,
            "bare_homepage": bool(data.bare_homepage_mask(pd.Series([scored_as])).iloc[0]),
            "models": models, "reasons": reasons}


def show_extracted(url, row, source, label, forest_model, score, top):
    """Print a URL scored outside the held-out rows, with its label."""
    table = explain.explain_one(forest_model, row, score, top=top)
    predicted = "phishing" if score >= 0.5 else "legitimate"
    print(f"\nURL: {url}")
    print(f"  risk score {score:.3f}  ->  band {table.attrs['risk_level']}  |  predicted {predicted}  "
          f"|  true label {label}")
    if source == "training":
        print("  NOTE: this URL was used for training, so its score is not an evaluation result.")
    else:
        print(f"  NOTE: {OUTSIDE_NOTE}.")
    print(f"  bare https://www homepage (the dataset's legitimate-URL format): "
          f"{bool(data.bare_homepage_mask(pd.Series([url])).iloc[0])}")
    print("  top contributions (SHAP, phishing probability units; + pushes towards phishing):")
    print(table.round(4).to_string(index=False))


def show(df, idx, cols, forest_model, score, top):
    url = df.loc[idx, "URL"]
    truth = "phishing" if data.get_target(df).loc[idx] == 1 else "legitimate"
    table = explain.explain_one(forest_model, df.loc[[idx], cols], score, top=top)
    predicted = "phishing" if score >= 0.5 else "legitimate"
    print(f"\nURL: {url}")
    print(f"  risk score {score:.3f}  ->  band {table.attrs['risk_level']}  |  predicted {predicted}  "
          f"|  true label {truth}")
    print(f"  bare https://www homepage (the dataset's legitimate-URL format): "
          f"{bool(data.bare_homepage_mask(df.loc[[idx], 'URL']).iloc[0])}")
    print("  top contributions (SHAP, phishing probability units; + pushes towards phishing):")
    print(table.round(4).to_string(index=False))


def main(url=None, n=3, top=3):
    manifest, forest_model, calibrated = load_models()
    run = "full data" if not manifest.get("sample") else f"--sample {manifest['sample']}"
    print(f"Models from main.py run of {manifest['written']} ({run}); "
          f"{manifest['n_test_rows']:,} held-out test URLs; feature set {PRIMARY}.")
    print(f"Bands: Low < {risk.LOW_MAX} <= Medium < {risk.HIGH_MIN} <= High "
          f"(calibration: {calibrated.method}, fitted on training rows only).")
    if manifest.get("calibration") not in (None, calibrated.method):
        print(f"WARNING: manifest.json records {manifest['calibration']} calibration but the loaded model "
              f"uses {calibrated.method}; rerun `python main.py`.")
    df, test_idx = test_rows(manifest)
    cols = manifest["feature_sets"][PRIMARY]
    if url is not None:
        try:
            scored_as = url_extractor.normalize(url)
        except ValueError as err:
            sys.exit(f"Cannot score this input: {err}")
        if scored_as != str(url).strip():
            print(f"Scored as {scored_as} (the dataset's URLs are lowercase and start with a scheme).")
        tables = url_extractor.build_tables(df)
        row, score, source = score_any_url(url, df, test_idx, cols, calibrated, tables)
        if source == "held-out":
            show(df, row.index[0], cols, forest_model, score, top)
            return
        label = "unknown"
        if source == "training":
            label = "phishing" if data.get_target(df).loc[row.index[0]] == 1 else "legitimate"
        show_extracted(scored_as, row, source, label, forest_model, score, top)
        return
    else:
        scores_all = risk.risk_score(calibrated, df.loc[test_idx, cols])
        rows = pick_examples(df, test_idx, scores_all, n)
    scores = risk.risk_score(calibrated, df.loc[rows, cols])
    for idx, score in zip(rows, scores):
        show(df, idx, cols, forest_model, float(score), top)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=None, help="a URL to score and explain (held-out test URL or any new URL)")
    parser.add_argument("--n", type=int, default=3, help="number of example URLs (default 3)")
    parser.add_argument("--top", type=int, default=3, help="features listed per URL (default 3)")
    args = parser.parse_args()
    main(args.url, args.n, args.top)
