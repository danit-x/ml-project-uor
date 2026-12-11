"""Reproduce the full-data Member 4 evidence from the repository root."""
import argparse
import hashlib
import json
import platform
import re
import subprocess
from importlib.metadata import version
from urllib.parse import urlsplit

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, auc, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve)
from threadpoolctl import threadpool_limits

from src import config, data, evaluate, features
from src.models import svm


OUT = config.RESULTS_DIR / "member4"
PRIMARY = features.PRIMARY_FEATURE_SET
BASE = "url_base"
PEERS = ("Logistic Regression", "Decision Tree", "Random Forest")
COUNTS = ("tn", "fp", "fn", "tp")
UCI_SHA256 = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"
# Reconstructions of the shared inputs for the published peer run at 8e2a4bb.
# Equal column counts alone would miss a change in an engineered feature's formula.
PEER_RUN_INPUTS = {
    "train_index": "a7fd8cf0e6e6a9a65e86c578a7349412120232ee",
    "test_index": "aaade05207ab4423cea3190c2b9df934ab6fd287",
    "feature_data": "159ce8c369a53da7291a68e4737dc946ffc074b9",
}


def inputs():
    digest = hashlib.sha256(config.RAW_FILE.read_bytes()).hexdigest()
    if digest != UCI_SHA256:
        raise ValueError("CSV differs from the verified UCI 967 archive")
    raw = data.load_raw()
    df = features.add_features(data.clean(raw))
    train, test = data.split_index(df)
    groups = data.group_ids(df)
    if set(groups.loc[train]) & set(groups.loc[test]):
        raise ValueError("URL group crosses the official holdout")
    X = df[features.candidate_columns()]
    y = data.get_target(df)
    folds = evaluate.cv_folds(X.loc[train], y.loc[train], groups.loc[train])
    provenance = dict(
        dataset_sha256=digest,
        raw_shape=list(raw.shape), missing_targets=int(raw[config.TARGET].isna().sum()),
        clean_rows=len(df), train_rows=len(train), test_rows=len(test),
        url_groups=int(groups.nunique()), shared_url_groups=0,
        seed=config.RANDOM_STATE, train_index=data.fingerprint(train),
        test_index=data.fingerprint(test),
        feature_data=data.fingerprint(X.loc[train], y.loc[train], groups.loc[train]),
        validation_indices=[data.fingerprint(train[v]) for _, v in folds],
        columns=features.build_feature_sets(df.loc[train]),
        python=platform.python_version(),
        packages={p: version(p) for p in ("scikit-learn", "numpy", "scipy", "pandas", "matplotlib")},
    )
    return df, X, y, groups, train, test, provenance


def write_csv(frame, name):
    frame.to_csv(OUT / name, index=False, lineterminator="\n")


def read_csv(name, directory=OUT):
    return pd.read_csv(directory / name)


def score_folds(X, y, groups, feature_set, candidates):
    rows = []
    for row in svm.grouped_scores(X, y, groups, feature_set, candidates):
        print(f"{feature_set} fold={row['fold']} C={row['C']:g} F1={row['f1']:.8f}", flush=True)
        rows.append(row)
    return pd.DataFrame(rows)


def tune():
    _, X, y, groups, train, _, provenance = inputs()
    X, y, groups = X.loc[train], y.loc[train], groups.loc[train]
    # Exercise the pipeline on a small subset of whole training groups first.
    sample = data.group_subset(groups, 2000)
    list(svm.grouped_scores(X.loc[sample], y.loc[sample], groups.loc[sample], candidates=[1.0]))
    folds = score_folds(X, y, groups, PRIMARY, svm.C_VALUES)
    summary = svm.summarize_scores(folds)
    chosen = float(summary.iloc[0].C)
    base = score_folds(X, y, groups, BASE, [chosen])
    write_csv(pd.concat([folds, base], ignore_index=True), "svm_folds.csv")
    write_csv(summary, "svm_tuning_summary.csv")
    log = dict(provenance=provenance, selection_rule=svm.SELECTION_RULE,
               C_values=svm.C_VALUES, selected_C=chosen,
               calibration="sigmoid, sklearn stratified cv=3 inside each training fit",
               estimator=str(svm.configured(C=chosen)), smoke_test_training_rows=len(sample),
               source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (OUT / "svm_tuning_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


def peer_results(provenance, y_test):
    """Validate the existing full-run artifacts before using their aggregate scores."""
    for key, expected in PEER_RUN_INPUTS.items():
        if provenance[key] != expected:
            raise ValueError(f"{key} differs from peer run 8e2a4bb; verify matching peer reports")
    reports = config.RESULTS_DIR
    protocol = json.loads((reports / "tuning" / "tuning_summary.json").read_text())["protocol"]
    if (protocol["sample"] is not None or protocol["n_train_rows"] != provenance["train_rows"]
            or protocol["features"] != provenance["columns"][PRIMARY]):
        raise ValueError("Primary features or training size differ from the full run")
    cv = read_csv("cv_results.csv", reports).set_index(["feature_set", "model"])
    test = read_csv("results.csv", reports).set_index(["feature_set", "model"])
    official = read_csv("official_comparison.csv", reports).set_index("model")
    by_format = read_csv("format_controlled.csv", reports).groupby("model")[list(COUNTS)].sum()
    rows = []
    for feature_set in (BASE, PRIMARY):
        for name in PEERS:
            training, held = cv.loc[(feature_set, name)], test.loc[(feature_set, name)]
            n = len(provenance["columns"][feature_set])
            expected = "official" if feature_set == PRIMARY else "secondary"
            if (held.protocol != expected or training.selection != "refitted per fold"
                    or held.n_features != n or training.n_features != n):
                raise ValueError(f"Incompatible report for {feature_set}/{name}")
            if (held.tp + held.fn != y_test.sum() or held.tn + held.fp != (y_test == 0).sum()):
                raise ValueError("Holdout class counts differ from the full run")
            row = dict(feature_set=feature_set, model=name, n_features=n,
                       source="reports/cv_results.csv + reports/results.csv")
            for metric in evaluate.CV_METRICS:
                for stat in ("mean", "std"):
                    key = f"{metric}_{stat}"
                    row[f"cv_{key}"] = training[key]
            for key in (*evaluate.CV_METRICS, *COUNTS, "brier"):
                row[f"test_{key}"] = held[key]
            if feature_set == PRIMARY:
                reference = official.loc[name]
                np.testing.assert_array_equal(by_format.loc[name], held[list(COUNTS)].astype(int))
                if reference.feature_set != PRIMARY or reference.n_features != n:
                    raise ValueError("Official comparison metadata mismatch")
                for key in row:
                    if key.startswith(("cv_", "test_")):
                        np.testing.assert_allclose(row[key], reference[key], atol=1e-12, rtol=0)
            rows.append(row)
    return rows


def host(url):
    value = str(url).strip()
    try:
        if not (value.startswith("//") or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", value)):
            value = "//" + value
        return urlsplit(value).hostname or None
    except ValueError:
        return None


def overlap_report(df, hosts, train, test):
    url_keys = data.url_group_keys(df)
    definitions = (("official_url_group", url_keys),
                   ("lowercase_entire_url_group", url_keys.str.lower()),
                   ("exact_hostname", hosts), ("strip_one_www", hosts.str.removeprefix("www.")))
    rows = []
    for kind, keys in definitions:
        fitting, held = keys.loc[train].dropna(), keys.loc[test].dropna()
        shared = set(fitting) & set(held)
        rows.append(dict(key=kind, train_keys=fitting.nunique(), test_keys=held.nunique(),
                         shared_keys=len(shared), seen_test_rows=int(held.isin(shared).sum()),
                         test_rows=len(test), missing_train=len(train)-len(fitting),
                         missing_test=len(test)-len(held)))
    return pd.DataFrame(rows)


def frozen_evaluation():
    df, X, y, _, train, test, provenance = inputs()
    log = json.loads((OUT / "svm_tuning_log.json").read_text())
    for key in ("dataset_sha256", "train_index", "test_index", "feature_data",
                "validation_indices", "columns", "seed"):
        if provenance[key] != log["provenance"][key]:
            raise ValueError(f"{key} changed since tuning")
    folds = read_csv("svm_folds.csv")
    summary = svm.summarize_scores(folds[folds.feature_set == PRIMARY])
    pd.testing.assert_frame_equal(summary, read_csv("svm_tuning_summary.csv"))
    if svm.BEST_C != summary.iloc[0].C or svm.BEST_C != log["selected_C"]:
        raise ValueError("Freeze BEST_C to the measured training CV winner first")
    if str(svm.build()) != log["estimator"]:
        raise ValueError("Frozen estimator configuration differs from the tuned configuration")
    truth = y.loc[test]
    rows = peer_results(provenance, truth)
    bare = data.bare_homepage_mask(df.loc[test, "URL"])
    baseline = read_csv("format_baseline.csv", config.RESULTS_DIR).iloc[0]
    rule_counts = confusion_matrix(truth, (~bare).astype(int), labels=[0, 1]).ravel()
    np.testing.assert_array_equal(rule_counts, [baseline[f"test_{c}"] for c in COUNTS])
    cols = provenance["columns"][PRIMARY]
    individual = pd.Series({c: roc_auc_score(y.loc[train], X.loc[train, c]) for c in cols},
                           name="training_auc")
    individual.index.name = "feature"
    hosts = df.URL.map(host).str.lower().str.rstrip(".")
    outputs = {"svm_single_feature_auc.csv": individual.reset_index(),
               "split_overlap.csv": overlap_report(df, hosts, train, test)}
    for feature_set in (BASE, PRIMARY):
        cols = provenance["columns"][feature_set]
        selected = folds[(folds.feature_set == feature_set) & (folds.C == svm.BEST_C)]
        cv = svm.summarize_scores(selected).iloc[0]
        # Same estimator and training rows as svm.train(), with fit-local warning evidence.
        model, warning_count = svm.fit_with_warnings(svm.build(), X.loc[train, cols], y.loc[train])
        held = X.loc[test, cols]
        metrics = evaluate.evaluate(model, held, truth)
        scores = model.predict_proba(held)[:, 1]
        metrics["brier"] = brier_score_loss(truth, scores)
        row = dict(feature_set=feature_set, model="SVM", n_features=len(cols),
                   fit_convergence_warnings=warning_count,
                   source=f"Member 4 grouped CV and frozen fit, C={svm.BEST_C:g}")
        row.update({f"cv_{k}": v for k, v in cv.items() if k.endswith(("_mean", "_std"))})
        row.update({f"test_{k}": v for k, v in metrics.items()})
        rows.append(row)
        if feature_set == PRIMARY:
            pred = model.predict(held)
            breakdown = []
            for name, mask in (("bare https://www homepage", bare), ("other URLs", ~bare)):
                counts = confusion_matrix(truth[mask], pred[mask], labels=[0, 1]).ravel()
                breakdown.append(dict(subset=name, n_rows=int(mask.sum()), **dict(zip(COUNTS, counts))))
            detail = pd.DataFrame(breakdown)
            np.testing.assert_array_equal(detail[list(COUNTS)].sum(), [metrics[c] for c in COUNTS])
            outputs["svm_format_errors.csv"] = detail
            known = hosts.loc[test].isin(hosts.loc[train].dropna())
            present = hosts.loc[test].notna()
            by_host = []
            for label, mask in (("seen", present & known), ("unseen", present & ~known),
                                ("unparsed", ~present)):
                if mask.any():
                    counts = confusion_matrix(truth[mask], pred[mask], labels=[0, 1]).ravel()
                    by_host.append(dict(exact_hostname=label, test_rows=int(mask.sum()),
                                        **dict(zip(COUNTS, counts))))
            by_host = pd.DataFrame(by_host)
            np.testing.assert_array_equal(by_host[list(COUNTS)].sum(), [metrics[c] for c in COUNTS])
            outputs["svm_hostname_errors.csv"] = by_host
            fpr, tpr, _ = roc_curve(truth, scores)
            np.testing.assert_allclose(auc(fpr, tpr), metrics["roc_auc"], atol=1e-12, rtol=0)
            outputs["svm_roc.csv"] = pd.DataFrame(dict(fpr=fpr, tpr=tpr))
    outputs["model_comparison.csv"] = pd.DataFrame(rows)
    for filename, frame in outputs.items():
        write_csv(frame, filename)


def figures():
    """Redraw every figure from aggregate CSVs, without loading data or fitting models."""
    plt.switch_backend("Agg")
    table = read_csv("model_comparison.csv")
    primary = table[table.feature_set == PRIMARY].set_index("model")
    reference = read_csv("format_baseline.csv", config.RESULTS_DIR).iloc[0]
    names = [*PEERS, "SVM"]
    directory = config.FIGURES_DIR
    directory.mkdir(exist_ok=True)
    for name in names:
        tn, fp, fn, tp = primary.loc[name, [f"test_{c}" for c in COUNTS]].astype(int)
        fig, ax = plt.subplots(figsize=(5.0, 4.3), layout="constrained")
        display = ConfusionMatrixDisplay(np.array([[tn, fp], [fn, tp]]), display_labels=["Legitimate", "Phishing"])
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format=",d")
        ax.set_title(f"{name} · held-out URLs\n{PRIMARY} · {tn+fp+fn+tp:,} rows")
        fig.savefig(directory / f"member4_cm_{name.lower().replace(' ', '_')}.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained", sharey=True)
    y = np.arange(len(names))
    panels = (("cv_f1_mean", "Grouped training CV", "Phishing F1"),
              ("test_f1", "Held-out classification", "Phishing F1"),
              ("test_roc_auc", "Held-out ranking", "ROC-AUC"))
    for ax, (key, title, metric) in zip(axes, panels):
        values = primary.loc[names, key]
        errors = primary.loc[names, "cv_f1_std"] if key == "cv_f1_mean" else None
        ax.errorbar(values, y, xerr=errors, fmt="o", capsize=4, color="#076676")
        for pos, value in enumerate(values):
            ax.annotate(f"{value:.6f}", (value, pos), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9)
        ax.axvline(reference[key], color="#923f1d", linestyle="--", label=f"Format rule {reference[key]:.6f}")
        ax.set(title=title, xlabel=metric, ylim=(len(names)-0.4, -0.65), xlim=(0.988, 1.001))
        ax.set_yticks(y, names)
        ax.grid(axis="x", alpha=0.2)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.39), frameon=False)
    fig.suptitle("Four models on url_engineered · CV whiskers show one fold standard deviation")
    fig.savefig(directory / "member4_four_model_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    for ax, key, title in zip(axes, ("cv_f1_mean", "test_f1"), ("Grouped training CV", "Held-out test")):
        both = table.pivot(index="model", columns="feature_set", values=key).loc[names]
        for i, name in enumerate(names):
            ax.plot(both.loc[name, [BASE, PRIMARY]], [i-0.16, i+0.16], color="0.7", zorder=0)
        for offset, feature_set, color, marker in ((-0.16, BASE, "#076676", "o"), (0.16, PRIMARY, "#923f1d", "D")):
            values = both[feature_set]
            ax.scatter(values, y+offset, color=color, marker=marker, label=feature_set)
            for i, value in enumerate(values):
                ax.annotate(f"{value:.6f}", (value, i+offset), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8.5)
        ax.set(title=title, xlabel="Phishing F1", ylim=(len(names)-0.45, -0.55), xlim=(0.989, 1.000))
        ax.set_yticks(y, names)
        ax.grid(axis="x", alpha=0.2)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False)
    fig.suptitle("Before and after URL feature engineering · identical rows, folds and model settings")
    fig.savefig(directory / "member4_feature_comparison.png", dpi=150)
    plt.close(fig)

    roc = read_csv("svm_roc.csv")
    svm_row = primary.loc["SVM"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    for ax in axes:
        ax.plot(roc.fpr, roc.tpr, color="#076676", label=f"SVM AUC {svm_row.test_roc_auc:.6f}")
        ax.plot([0, 1], [0, 1], color="0.6", ls=":")
        ax.scatter(svm_row.test_fp / (svm_row.test_fp + svm_row.test_tn), svm_row.test_recall,
                   marker="D", color="#923f1d", label="Frozen classifier")
        ax.set(xlabel="False positive rate", ylabel="True positive rate")
    axes[0].set(title="Full ROC", xlim=(-0.025, 1.025), ylim=(-0.025, 1.025))
    axes[1].set(title="Low false positive rates", xlim=(-0.0005, 0.02), ylim=(0.97, 1.001))
    axes[0].legend(loc="lower right")
    fig.suptitle("SVM · held-out url_engineered")
    fig.savefig(directory / "member4_svm_roc.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"tune": tune, "evaluate": frozen_evaluation, "figures": figures}
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        stages[args.stage]()


if __name__ == "__main__":
    main()
