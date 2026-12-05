"""Tests for Experiment 4 (feature importance), on small synthetic data (no download needed)."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from experiments import exp4_feature_importance as exp4
from phishing_detection import config
from phishing_detection.models import get_models


def make_xy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = pd.Series(rng.integers(0, 2, n), name=config.TARGET)
    X = pd.DataFrame({
        "strong_signal": y * 3 + rng.normal(0, 0.5, n),   # clearly informative
        "weak_signal": y * 0.5 + rng.normal(0, 1, n),     # mildly informative
        "noise_a": rng.normal(0, 1, n),
        "noise_b": rng.normal(0, 1, n),
    })
    return X, y


@pytest.fixture
def split():
    X, y = make_xy()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE)


@pytest.fixture
def out_dirs(tmp_path, monkeypatch):
    for attr, sub in [("TABLES_DIR", "tables"), ("FIGURES_DIR", "figures"), ("MODELS_DIR", "models")]:
        monkeypatch.setattr(config, attr, tmp_path / sub)
    (tmp_path / "models").mkdir()
    return tmp_path


def test_load_model_uses_the_tuned_model_for_its_own_feature_set(split, out_dirs):
    X_train, _, y_train, _ = split
    for feature_set, n_trees in [("full", 7), ("ablated", 11)]:
        forest = get_models()["random_forest"].set_params(clf__n_estimators=n_trees).fit(X_train, y_train)
        joblib.dump(forest, config.MODELS_DIR / f"exp3_{feature_set}_random_forest.joblib")

    model, source = exp4.load_model("random_forest", "ablated", X_train, y_train)
    assert source == "tuned"
    assert model.named_steps["clf"].n_estimators == 11  # not the "full" model


def test_load_model_falls_back_to_default_with_a_warning(split, out_dirs):
    X_train, _, y_train, _ = split
    with pytest.warns(UserWarning, match="not found"):
        model, source = exp4.load_model("random_forest", "full", X_train, y_train)
    assert source == "default"
    assert hasattr(model.named_steps["clf"], "feature_importances_")


def test_load_model_rejects_a_model_trained_on_other_columns(split, out_dirs):
    X_train, _, y_train, _ = split
    stale = get_models()["decision_tree"].fit(X_train[["noise_a", "noise_b"]], y_train)
    joblib.dump(stale, config.MODELS_DIR / "exp3_full_decision_tree.joblib")
    with pytest.raises(ValueError, match="different columns"):
        exp4.load_model("decision_tree", "full", X_train, y_train)


def test_lr_coefficient_sign_points_toward_phishing(split):
    X_train, _, y_train, _ = split
    logreg = get_models()["logistic_regression"].fit(X_train, y_train)
    assert exp4.lr_coefficients(logreg, X_train.columns)["strong_signal"] > 0  # higher -> phishing


def test_tree_rules_name_the_features(split):
    X_train, _, y_train, _ = split
    tree = get_models()["decision_tree"].fit(X_train, y_train)
    assert "strong_signal" in exp4.tree_rules(tree, X_train.columns)


def test_combine_ranks_and_agreement(split):
    X_train, X_test, y_train, y_test = split
    forest = get_models()["random_forest"].fit(X_train, y_train)
    logreg = get_models()["logistic_regression"].fit(X_train, y_train)
    table = exp4.combine(exp4.impurity_importance(forest, X_train.columns),
                         exp4.permutation_view(forest, X_test, y_test, n_repeats=3),
                         exp4.lr_coefficients(logreg, X_train.columns))
    assert set(table["feature"]) == set(X_train.columns)
    top = table.iloc[0]
    assert top["feature"] == "strong_signal"
    assert (top[["rank_impurity", "rank_permutation", "rank_lr"]] == 1).all()
    agreement = exp4.method_agreement(table)
    assert agreement.shape == (3, 4) and (agreement.iloc[:, 1:].abs() <= 1).all(axis=None)


def test_exp4_end_to_end_on_synthetic_data(out_dirs, monkeypatch):
    X, y = make_xy(n=800, seed=1)
    raw = X.assign(label=1 - y, NoOfImage=np.random.default_rng(2).integers(0, 9, len(X)))
    monkeypatch.setattr(exp4, "load_raw", lambda: raw)
    monkeypatch.setattr(config, "FEATURE_SETS", {"full": None, "ablated": ["strong_signal", "noise_a"]})

    with pytest.warns(UserWarning):  # no Experiment 3 models in the temp folder
        exp4.main(n_repeats=2, top_n=3)

    table = pd.read_csv(out_dirs / "tables" / "exp4_feature_importance.csv")
    assert set(table["feature_set"]) == {"full", "ablated"} and set(table["model_source"]) == {"default"}
    assert len(table[table["feature_set"] == "ablated"]) == 2
    assert table[table["feature_set"] == "full"].iloc[0]["feature"] == "strong_signal"
    assert set(pd.read_csv(out_dirs / "tables" / "exp4_method_agreement.csv")["feature_set"]) == {"full", "ablated"}
    for feature_set in ("full", "ablated"):
        assert (out_dirs / "tables" / f"exp4_tree_rules_{feature_set}.txt").exists()
        assert (out_dirs / "figures" / "exp4" / f"exp4_importance_{feature_set}.png").exists()
        assert (out_dirs / "figures" / "exp4" / f"exp4_coefficients_{feature_set}.png").exists()
