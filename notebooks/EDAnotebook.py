

# EDA Notebook 

# Analyzing the PhiUSIIL Phishing URL dataset

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from phishing_detection.data import load_raw
from phishing_detection.preprocess import clean
from phishing_detection import config
from sklearn.metrics import roc_auc_score
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")  # Use a non-interactive backend for plotting
import matplotlib.pyplot as plt
import seaborn as sns

COLORS = {"Phishing": "#FF6B6B", "Legitimate": "#4ECDC4"}


## Load the raw data
raw = load_raw()
print(f"Raw data shape: {raw.shape}")
print(raw.head())
print(raw.dtypes)


## Class Balance
labels = raw[config.RAW_TARGET].map({0: "Phishing", 1: "Legitimate"})

class_counts = labels.value_counts()
class_percentages = labels.value_counts(normalize=True) * 100

print("\nClass Counts:")
print(class_counts)

print("\nClass Percentages:")
print(class_percentages)

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(class_counts.index, class_counts.values, color=[COLORS[class_name] for class_name in class_counts.index])

ax.set_title("Phishing vs Legitimate Class Distribution", fontsize=14, fontweight="bold")

ax.set_xlabel("")
ax.set_ylabel("Number of URLs")

for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(bar.get_height())}", ha="center", va="bottom")

plt.tight_layout()
plt.show()

## Dropped text columns and their unique values

text_columns = [column for column in ["URL", "Domain", "TLD", "Title"] if column in raw.columns]

text_summary = pd.DataFrame({"dtype": raw[text_columns].dtypes, "unique_values": raw[text_columns].nunique(), "missing_values": raw[text_columns].isna().sum()})

print("\nText Columns Summary:")
print(text_summary)

for column in text_columns:
    print(f"\nExamples from {column}:")
    print(raw[column].drop_duplicates().head())


## Cleaning the data

cleaned = clean(raw, verbose=False)

x = cleaned.drop(columns=[config.TARGET])
y = cleaned[config.TARGET]

print(f"Cleaned data shape: {cleaned.shape}")
print("\nSummary Statistics:")
print(x.describe().T)
print("\nData type counts:")
print(x.dtypes.value_counts())

plot_data = cleaned.copy()

plot_data["Class"] = plot_data[config.TARGET].map({0: "Legitimate", 1: "Phishing"})

## Feature Distribution

features = x.columns

fig, axes = plt.subplots(4, 3, figsize=(15, 14))
axes = axes.flatten()

plot_features = features[:12]  # Plot only the first 12 features for clarity
plot_data["Class"] = plot_data[config.TARGET].map({0: "Legitimate", 1: "Phishing"})

for ax, feature in zip(axes, features[:12]):
    sns.histplot(data = plot_data, x = feature, hue = "Class", stat = "density", common_norm = False, element = "step", ax = ax, palette = COLORS)
    ax.set_title(feature)

for ax in axes[len(plot_features):]:
    ax.remove()  # Remove unused subplots

fig.suptitle("Feature Distributions by Class", fontsize=16, fontweight="bold")

plt.tight_layout()
plt.show()


## Feature Correlation


correlation_matrix = cleaned.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(14, 10))

sns.heatmap(correlation_matrix, cmap = "coolwarm", center = 0, linewidths = 0.3, ax = ax)

ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")


fig.tight_layout()
plt.show(block=True)
plt.close(fig)

## Feature Selection

results = []

for feature in x.columns:
    auc = roc_auc_score(y, x[feature])
    results.append({"feature": feature, "auc": auc, "symmetric_auc": max(auc, 1 - auc)})

auc_results = (pd.DataFrame(results).sort_values(by="symmetric_auc", ascending=False))

print("\nIndividual Feature Separation:")
print(auc_results.to_string(index=False))


top_features = (auc_results.head(15).sort_values("symmetric_auc"))

fig, ax = plt.subplots(figsize=(8, 6))

sns.barplot(data = top_features, x = "symmetric_auc", y = "feature", color = "#6A51A3", ax=ax)

ax.set_xlabel("One-feature AUC")
ax.set_ylabel("Feature")
ax.set_title("Indivdual Feature Class Seperation", fontsize=14, fontweight="bold")
ax.set_xlim(0.5, 1.0)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding = 3)

plt.tight_layout()
plt.show()

## Ablation Decision

print("\nAblation Decision:")
print("Features removed from ablated set:")
for feature in config.ABLATED_EXCLUDE:
    print(f" - {feature}")

print("Number of full features:", len(x.columns))
print("Number of ablated features:", len(config.FEATURE_SETS["ablated"]))





