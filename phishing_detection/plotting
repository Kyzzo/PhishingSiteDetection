"""Shared plot style so every figure in the report looks the same.

Owner: Wilfred (Week 1). Call apply_style() once at the top of any script that plots.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colorblind-safe palette (Okabe-Ito). Keep model colors fixed across all figures.
COLORS = {
    "phishing": "#D55E00",
    "legitimate": "#0072B2",
    "neutral": "#6B7280",
    "logistic_regression": "#009E73",
    "decision_tree": "#E69F00",
    "random_forest": "#0072B2",
}

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}


def apply_style() -> None:
    """Set matplotlib defaults used by all report figures."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.3,
        "legend.frameon": False,
    })


def save_figure(fig, path: Path) -> None:
    """Save a figure (creating the folder), then close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def barh_top(ax, names, values, color, xlabel, title, errors=None) -> None:
    """Horizontal bar chart with the largest value at the top."""
    names, values = list(names)[::-1], list(values)[::-1]
    err = None if errors is None else list(errors)[::-1]
    ax.barh(names, values, xerr=err, color=color, capsize=2)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
