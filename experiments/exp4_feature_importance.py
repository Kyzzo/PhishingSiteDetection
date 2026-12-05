"""Experiment 4: analyze which features drive the strongest model's predictions.

Owner: Wilfred (Weeks 3-5).
Run: python -m experiments.exp4_feature_importance
"""

Run: python -m experiments.exp4_feature_importance
(Run Experiment 3 first.)
"""
import argparse
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.tree import export_text

from phishing_detection import config
from phishing_detection.data import load_raw
from phishing_detection.evaluate import save_table
from phishing_detection.models import get_models
from phishing_detection.plotting import COLORS, apply_style, barh_top, save_figure
from phishing_detection.preprocess import clean, train_test

TOP_N = 15


def load_model(name: str, feature_set: str, X_train, y_train):
    """Return (fitted model, "tuned" or "default") for one model name and feature set.

    Uses the tuned model Experiment 3 saved for this feature set. If it isn't there, trains
    the default model on X_train and warns. A saved model whose columns don't match X_train is
    stale (made with a different feature set), so that fails loudly instead of giving wrong numbers.
    """
    path = config.MODELS_DIR / f"exp3_{feature_set}_{name}.joblib"
    if not path.exists():
        warnings.warn(f"{path.name} not found; using the default {name}. "
                      "Run `python -m experiments.exp3_tuning` first for the final results.")
        return get_models()[name].fit(X_train, y_train), "default"

    model = joblib.load(path)
    saved_columns = list(getattr(model, "feature_names_in_", X_train.columns))
    if saved_columns != list(X_train.columns):
        raise ValueError(f"{path.name} was trained on different columns than the '{feature_set}' "
                         "feature set. Rerun Experiment 3.")
    return model, "tuned"


def impurity_importance(model, feature_names) -> pd.Series:
    """Mean decrease in impurity from the forest inside the pipeline."""
    return pd.Series(model.named_steps["clf"].feature_importances_, index=feature_names, name="rf_impurity")


def permutation_view(model, X_test, y_test, n_repeats: int) -> pd.DataFrame:
    """Drop in F1 on the test set when each feature is shuffled (mean and std over repeats)."""
    result = permutation_importance(
        model, X_test, y_test, scoring=config.SCORING, n_repeats=n_repeats,
        random_state=config.RANDOM_STATE)  # the forest already uses all cores when predicting
    return pd.DataFrame({"perm_f1_mean": result.importances_mean, "perm_f1_std": result.importances_std},
                        index=X_test.columns)


def lr_coefficients(model, feature_names) -> pd.Series:
    """Coefficients of a Logistic Regression pipeline. Its scaler makes them comparable
    across features. Positive means higher values push toward phishing."""
    return pd.Series(model.named_steps["clf"].coef_[0], index=feature_names, name="lr_coef")


def tree_rules(model, feature_names, max_depth: int = 3) -> str:
    """Text of the top levels of a Decision Tree pipeline (its most important splits)."""
    return export_text(model.named_steps["clf"], feature_names=list(feature_names), max_depth=max_depth)


def combine(impurity: pd.Series, perm: pd.DataFrame, coef: pd.Series) -> pd.DataFrame:
    """One table with every view and each view's rank (1 = most important), best first."""
    table = pd.concat([impurity, perm, coef], axis=1)
    table["lr_abs_coef"] = table["lr_coef"].abs()
    for rank_col, value_col in [("rank_impurity", "rf_impurity"), ("rank_permutation", "perm_f1_mean"),
                                ("rank_lr", "lr_abs_coef")]:
        table[rank_col] = table[value_col].rank(ascending=False, method="min").astype(int)
    table = table.sort_values(["perm_f1_mean", "rf_impurity"], ascending=False)
    table.index.name = "feature"
    return table.reset_index()


def method_agreement(table: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between the three rankings (1 = same order)."""
    ranks = table[["rank_impurity", "rank_permutation", "rank_lr"]]
    return ranks.corr(method="spearman").round(3).rename_axis("method").reset_index()


def plot_importance(table: pd.DataFrame, feature_set: str, top_n: int) -> None:
    """Three panels: forest impurity, permutation importance, and |LR coefficient|."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    panels = [
        ("rf_impurity", COLORS["random_forest"], "Mean decrease in impurity", "Random Forest impurity", None),
        ("perm_f1_mean", COLORS["phishing"], "Drop in F1 when shuffled", "Permutation importance (test set)",
         "perm_f1_std"),
        ("lr_abs_coef", COLORS["logistic_regression"], "|standardized coefficient|", "Logistic Regression", None),
    ]
    for ax, (column, color, xlabel, title, err) in zip(axes, panels):
        top = table.sort_values(column, ascending=False).head(top_n)
        barh_top(ax, top["feature"], top[column], color, xlabel, title,
                 errors=None if err is None else top[err])
    fig.suptitle(f"Top {top_n} features by method ({feature_set} feature set)", fontweight="bold")
    save_figure(fig, config.figures_dir("exp4") / f"exp4_importance_{feature_set}.png")


def plot_coefficients(table: pd.DataFrame, feature_set: str, top_n: int) -> None:
    """Signed coefficients: which features push toward phishing and which toward legitimate."""
    top = table.sort_values("lr_abs_coef", ascending=False).head(top_n).iloc[::-1]
    colors = [COLORS["phishing"] if c > 0 else COLORS["legitimate"] for c in top["lr_coef"]]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top["feature"], top["lr_coef"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardized coefficient (positive = toward phishing)")
    ax.set_title(f"Logistic Regression coefficients ({feature_set} feature set)")
    ax.grid(axis="y", visible=False)
    save_figure(fig, config.figures_dir("exp4") / f"exp4_coefficients_{feature_set}.png")


def run_feature_set(cleaned: pd.DataFrame, feature_set: str, n_repeats: int, top_n: int):
    """All importance views for one feature set. Writes figures and tree rules; returns
    (importance table, agreement table)."""
    X_train, X_test, y_train, y_test = train_test(cleaned, feature_set)
    forest, source = load_model("random_forest", feature_set, X_train, y_train)
    logreg, lr_source = load_model("logistic_regression", feature_set, X_train, y_train)
    tree, tree_source = load_model("decision_tree", feature_set, X_train, y_train)
    sources = {source, lr_source, tree_source}
    print(f"[{feature_set}] {X_train.shape[1]} features, models: {', '.join(sorted(sources))}", flush=True)

    columns = X_train.columns
    table = combine(impurity_importance(forest, columns),
                    permutation_view(forest, X_test, y_test, n_repeats),
                    lr_coefficients(logreg, columns))
    table.insert(0, "feature_set", feature_set)
    table.insert(1, "model_source", sources.pop() if len(sources) == 1 else "mixed")

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (config.TABLES_DIR / f"exp4_tree_rules_{feature_set}.txt").write_text(tree_rules(tree, columns))
    plot_importance(table, feature_set, top_n)
    plot_coefficients(table, feature_set, top_n)

    agreement = method_agreement(table)
    agreement.insert(0, "feature_set", feature_set)
    return table, agreement


def main(feature_sets=("full", "ablated"), n_repeats=10, top_n=TOP_N):
    apply_style()
    cleaned = clean(load_raw())
    tables, agreements = [], []
    for feature_set in feature_sets:
        table, agreement = run_feature_set(cleaned, feature_set, n_repeats, top_n)
        tables.append(table)
        agreements.append(agreement)
        with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
            print(table.head(10)[["feature", "rf_impurity", "perm_f1_mean", "lr_coef"]].to_string(index=False))

    save_table(pd.concat(tables, ignore_index=True), "exp4_feature_importance.csv")
    save_table(pd.concat(agreements, ignore_index=True), "exp4_method_agreement.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feature-sets", nargs="+", choices=list(config.FEATURE_SETS),
                        default=["full", "ablated"])
    parser.add_argument("--n-repeats", type=int, default=10, help="permutation repeats per feature")
    parser.add_argument("--top-n", type=int, default=TOP_N, help="features shown in the plots")
    args = parser.parse_args()
    main(args.feature_sets, args.n_repeats, args.top_n)
