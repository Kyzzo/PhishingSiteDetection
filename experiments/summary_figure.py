import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from phishing_detection import config

MODELS = ["logistic_regression", "decision_tree", "random_forest"]
LABELS = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree", "random_forest": "Random Forest"}
COLORS = {"logistic_regression": "#5CFF47", "decision_tree": "#E6008A", "random_forest": "#5F009E"}
SET_STYLE = {"ablated": ("o", "Ablated (URL only)"), "full": ("s", "Full")}
METHOD_STYLE = {"rf": ("-", "Random Forest importance"), "mutual_info": ("--", "Mutual information")}

def plot_experiment1(ax, exp1: pd.DataFrame) -> None:
    offsets = {"ablated": -0.1, "full": 0.1}
    for feature_set, (marker, label) in SET_STYLE.items():
        part = exp1[exp1["feature_set"] == feature_set].set_index("model")
        if part.empty:
            continue
        for i, model in enumerate(MODELS):
            f1 = part.loc[model, "f1"]
            x = i + offsets[feature_set]
            ax.scatter(x, f1, marker = marker, s = 60, color = COLORS[model], zorder = 3)
            ax.annotate(f"{f1:.4f}", (x, f1), textcoords = "offset points", xytext = (0, 7), ha = "center", fontsize = 8)
            span = max(1.0 - exp1["f1"].min(), 0.002)
            ax.set_ylim(exp1["f1"].min() - 0.25 * span, 1.0 + 0.3 * span)
            ax.set_xlim(-0.6, len(MODELS) - 0.4)
            ax.set_xticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
            ax.set_ylabel("Test F1 (zoomed axis; phishing = positive)")
            ax.set_title("Experiment 1: Default Models")
            ax.grid(axis="y", alpha=0.3)
            handles = [plt.Line2D([], [], marker = marker, color = "gray", linestyle = "", markersize = 7, label = label) for marker, label in SET_STYLE.values()]
            ax.legend(handles=handles, loc = "upper center", bbox_to_anchor=(0.5, -0.1), ncol = 2, fontsize = 8, frameon=False)


def plot_experiment2(ax, exp2: pd.DataFrame, feature_set: str) -> None:
    part = exp2[exp2["feature_set"] == feature_set]
    reference = part[part["ranking"] == "all"]
    n_all = int(reference["k"].iloc[0])
    
    for model in MODELS:
        ref_f1 = reference.loc[reference["model"] == model, "f1"].iloc[0]
        for method, (linestyle, _) in METHOD_STYLE.items():
            rows = part[(part["ranking"] == method) & (part["model"] == model)].sort_values("k")
            xs = rows["k"].tolist() + [n_all]
            ys = rows["f1"].tolist() + [ref_f1]
            ax.plot(xs, ys, linestyle = linestyle, marker = "o", markersize = 4, color = COLORS[model])

    ax.set_xticks(sorted(set(part["k"])))
    ax.set_xlabel(f"Number of features kept ({n_all} = all features)")
    ax.set_ylabel("Test F1")
    ax.set_title(f"Experiment 2: fewer features ({feature_set} set)")
    ax.grid(alpha = 0.3)

    handles = [plt.Line2D([], [], color = COLORS[m], marker = "o", markersize = 4, label = LABELS[m]) for m in MODELS]
    handles += [plt.Line2D([], [], color = "black", linestyle = ls, label = label) for ls, label in METHOD_STYLE.values()]
    ax.legend(handles = handles, loc = "upper center", bbox_to_anchor = (0.5, -0.17), ncol = 3, fontsize = 8, frameon = False)

def main(feature_set: str = "ablated") -> None:
    exp1 = pd.read_csv(config.TABLES_DIR / "exp1_full_features.csv")
    exp2 = pd.read_csv(config.TABLES_DIR / "exp2_feature_selection.csv")
    if feature_set not in set(exp2["feature_set"]):
        raise SystemExit(f"No '{feature_set}' rows in exp2_feature_selection.csv. Run experiment 2 first.")

    fig, (left, right) = plt.subplots(1, 2, figsize = (12, 4.8))
    plot_experiment1(left, exp1)
    plot_experiment2(right, exp2, feature_set)
    fig.tight_layout()

    out = config.figures_dir("summary") / "exp1_exp2_summary.png"
    out.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out, dpi = 200, bbox_inches = "tight")
    print(f"Saved {out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Summary figure for experiments 1 and 2")
    parser.add_argument("--feature_set", choices = list(config.FEATURE_SETS), default = "ablated", help = "which feature set to show in the experiment 2 panel")
    args = parser.parse_args()
    main(args.feature_set)