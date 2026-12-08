"""Error analysis: which test URLs do the tuned models get wrong, and why?

Run: python -m experiments.error_analysis
(Run Experiment 3 first.)

Every legitimate URL in PhiUSIIL starts with "https://www.", so on the whole test set a model can
score highly by spotting that prefix. This scores each tuned model (ablated features) on all test
URLs and again on only the URLs with the prefix, where it gives nothing away. It also lists every
test URL the Random Forest got wrong.
"""
import pandas as pd

from experiments.exp4_feature_importance import load_model
from phishing_detection import config
from phishing_detection.data import load_raw
from phishing_detection.evaluate import holdout_metrics, save_table
from phishing_detection.preprocess import clean, train_test

PREFIX = "https://www."
FEATURE_SET = "ablated"
MODELS = ["logistic_regression", "decision_tree", "random_forest"]
ERRORS_MODEL = "random_forest"  # the model whose mistakes are listed one by one


def subset_scores(y_true: pd.Series, y_pred: pd.Series, urls: pd.Series) -> list[dict]:
    """Test metrics on all URLs, and on only the URLs that start with PREFIX."""
    has_prefix = urls.str.startswith(PREFIX)
    rows = []
    for name, mask in [("all", pd.Series(True, index=urls.index)), (f"{PREFIX} only", has_prefix)]:
        rows.append({"test_urls": name, "n_urls": int(mask.sum()), "n_phishing": int(y_true[mask].sum()),
                     **holdout_metrics(y_true[mask], y_pred[mask])})
    return rows


def list_errors(y_true: pd.Series, y_pred: pd.Series, urls: pd.Series) -> pd.DataFrame:
    """One row per wrong prediction: the error type, the URL, and whether it starts with PREFIX."""
    wrong = y_true != y_pred
    errors = pd.DataFrame({
        "error": y_true[wrong].map({1: "missed phishing", 0: "false alarm"}),
        "url": urls[wrong],
        "has_prefix": urls[wrong].str.startswith(PREFIX),
    })
    return errors.sort_values(["error", "url"], ascending=[False, True]).reset_index(drop=True)


def main():
    raw = load_raw()
    X_train, X_test, y_train, y_test = train_test(clean(raw), FEATURE_SET)
    urls = raw.loc[X_test.index, "URL"]  # clean() drops the URL column but keeps the row index

    rows = []
    for name in MODELS:
        model, source = load_model(name, FEATURE_SET, X_train, y_train)
        y_pred = pd.Series(model.predict(X_test), index=X_test.index)
        rows += [{"model": name, "model_source": source, **row} for row in subset_scores(y_test, y_pred, urls)]
        if name == ERRORS_MODEL:
            errors = list_errors(y_test, y_pred, urls)

    scores = save_table(rows, "error_analysis_scores.csv")
    save_table(errors, "error_analysis_errors.csv")

    print(scores[["model", "test_urls", "n_phishing", "f1", "recall", "precision", "fn", "fp"]]
          .round(3).to_string(index=False))
    missed = errors[errors["error"] == "missed phishing"]
    print(f"\n{ERRORS_MODEL}: {len(missed)} missed phishing URLs, {missed['has_prefix'].sum()} of them "
          f"start with {PREFIX}; {len(errors) - len(missed)} false alarms")


if __name__ == "__main__":
    main()
