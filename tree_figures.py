"""Regenerate Notebook 02 figures with python tree_figures.py after main.py."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.tree import plot_tree

from src import config, data, features
from src.models import tree


def save_figures(model, X_test, y_test, directory):
    """Use the same fitted classifier for all three panels."""
    directory.mkdir(parents=True, exist_ok=True)
    labels = ["Legitimate", "Phishing"]

    def save(fig, name):
        fig.savefig(directory / f"dt_{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, labels=[0, 1], display_labels=labels,
        values_format=",d", cmap="Blues", colorbar=False, ax=ax,
        text_kw={"fontsize": 16},
    )
    ax.set_title(f"Decision Tree  |  {len(y_test):,} held-out URLs", pad=16)
    save(fig, "confusion_matrix")

    fig, ax = plt.subplots(figsize=(32, 10))
    plot_tree(model, max_depth=3, feature_names=list(X_test.columns),
              class_names=labels, filled=True, rounded=True, impurity=False,
              proportion=True, fontsize=7, ax=ax)
    ax.set_title("Decision Tree  |  Training split, depths 0–3  •  (…) continues below", fontsize=17)
    save(fig, "top_levels")

    importance = pd.Series(model.feature_importances_, index=X_test.columns)
    top = importance.nlargest(10).sort_values() * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(top.index, top, color="#176d85")
    ax.bar_label(bars, fmt="%.2f%%", padding=5)
    ax.set_xlim(0, top.max() * 1.18)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Share of total weighted impurity decrease (%)")
    ax.set_title("Decision Tree  |  Ten leading training features", pad=14)
    save(fig, "feature_importance")


def main():
    df = features.add_features(data.load_clean_data())
    train_idx, _ = data.split_index(df)
    primary = features.PRIMARY_FEATURE_SET
    cols = features.build_feature_sets(df.loc[train_idx])[primary]
    X_train, X_test, y_train, y_test = data.split(df, cols)
    model = tree.train(X_train, y_train)
    results = pd.read_csv(config.RESULTS_DIR / "results.csv")
    row = results.set_index(["feature_set", "model"]).loc[(primary, "Decision Tree")]
    counts = confusion_matrix(y_test, model.predict(X_test), labels=[0, 1]).ravel()
    if counts.tolist() != row[["tn", "fp", "fn", "tp"]].tolist():
        raise ValueError(f"Holdout counts {counts} differ from reports/results.csv")
    save_figures(model, X_test, y_test, config.FIGURES_DIR)


if __name__ == "__main__":
    main()
