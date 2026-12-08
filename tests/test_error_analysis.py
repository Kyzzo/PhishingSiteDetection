"""Tests for the error analysis, on a few hand-made URLs (no download needed)."""
import pandas as pd
import pytest

from experiments import error_analysis as ea

INDEX = [10, 3, 7, 5, 8]  # not 0..n, like the real test split
URLS = pd.Series(["https://www.real.com", "https://www.odd.photography", "https://www.fake-bank.com",
                  "https://www.fake-post.com", "http://evil.xyz"], index=INDEX)
Y_TRUE = pd.Series([0, 0, 1, 1, 1], index=INDEX)
Y_PRED = pd.Series([0, 1, 0, 1, 1], index=INDEX)


def test_subset_scores_uses_only_prefixed_urls_for_the_second_row():
    everything, prefixed = ea.subset_scores(Y_TRUE, Y_PRED, URLS)
    assert (everything["n_urls"], everything["n_phishing"]) == (5, 3)
    assert (prefixed["n_urls"], prefixed["n_phishing"]) == (4, 2)
    assert everything["recall"] == pytest.approx(2 / 3)
    assert prefixed["recall"] == pytest.approx(1 / 2)


def test_list_errors_labels_each_mistake_with_its_url():
    errors = ea.list_errors(Y_TRUE, Y_PRED, URLS)
    assert dict(zip(errors["url"], errors["error"])) == {
        "https://www.fake-bank.com": "missed phishing",
        "https://www.odd.photography": "false alarm",
    }
    assert errors["has_prefix"].all()
