# Machine Learning-Based Phishing Website Detection

**The First Group:** Joshua Groh, Paul O'brien, Talan Tran, Wilfred Vergara

We compare Logistic Regression, Decision Tree, and Random Forest on the
[PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).
We test whether feature selection and hyperparameter tuning help, and look at which URL and
page features drive the predictions. We focus on **recall** and **F1** with **phishing as the positive class**.

> **Status:** all five experiments and the error analysis are implemented, with results in `results/`
> and write-ups in `reports/`. [SCHEDULE.md](SCHEDULE.md) has the original plan and who owned what.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_data.py # saves data/raw/PhiUSIIL_Phishing_URL_Dataset.csv
pytest                          # tests on synthetic data
```

## Running the experiments

To regenerate everything in `results/` in one go:

```bash
python scripts/run_all.py            # all experiments in order, stops at the first failure
python scripts/run_all.py --quick    # faster: fewer tuning settings, normalized URLs only
python scripts/run_all.py --help     # --only, --skip, --keep-going, --tests
```

Or run each command from the repo root:

| # | Command | Question | Outputs |
|---|---------|----------|---------|
| 1 | `python -m experiments.exp1_full_features` | Which model works best on all usable features? | `results/tables/exp1_full_features.csv`, confusion matrices in `results/figures/exp1/` |
| 2 | `python -m experiments.exp2_feature_selection --k 10 15 20` | Does a smaller feature set keep performance and cut training time? | `results/tables/exp2_feature_selection.csv`, `exp2_feature_ranking.csv` |
| 3 | `python -m experiments.exp3_tuning --n-iter 20` | How much does CV hyperparameter tuning help over the defaults? | `results/tables/exp3_tuning.csv`, `exp3_best_params.json`, `results/models/*.joblib`, confusion matrices in `results/figures/exp3/` |
| 4 | `python -m experiments.exp4_feature_importance` | Which features matter most? | `results/tables/exp4_feature_importance.csv`, importance plots in `results/figures/exp4/` |
| 5 | `python -m experiments.exp5_deep_learning` | Can a deep learning model on the raw URL text match models on engineered features? | `results/tables/exp5_deep_learning.csv`, CNN training history, a confusion matrix for every model in `results/figures/exp5/` |
| Errors | `python -m experiments.error_analysis` (after 3) | Which URLs do the tuned models get wrong, and how do they score when the `https://www.` prefix gives nothing away? | `results/tables/error_analysis_scores.csv`, `error_analysis_errors.csv` |

## Project layout

```
phishing_detection/     reusable package
  config.py             paths, seed, split size, CV folds, columns to drop
  data.py               download and load the raw CSV
  preprocess.py         drop columns, dedupe, flip label, stratified split
  models.py             default LR / DT / RF pipelines (LR includes StandardScaler)
  evaluate.py           CV and held-out metrics, confusion matrix plots, CSV output
  features.py           feature ranking (RF importance, mutual information)
  tuning.py             hyperparameter search spaces and RandomizedSearchCV
experiments/            one script per experiment, plus the error analysis
scripts/download_data.py
notebooks/              EDA and scratch work
tests/                  pytest smoke tests
data/raw, data/processed    (gitignored)
results/figures/<exp>/, results/tables, results/models   (one figures folder per experiment)
```

## Preprocessing decisions (the spec for `preprocess.py`)

- **Target:** the raw `label` is 1 = legitimate and 0 = phishing. `preprocess.clean` replaces it
  with `is_phishing` (1 = phishing), so the default sklearn precision, recall, and F1 score phishing.
- **Dropped columns:** `FILENAME` (an identifier), plus the raw-text columns `URL`, `Domain`, `TLD`, and `Title`.
  Their signal is already in the engineered numeric features, such as `TLDLegitimateProb` and `DomainTitleMatchScore`.
  To change this, edit `DROP_COLUMNS` in `config.py`. This is provisional until the Week 1 EDA
  decides, per model, whether to encode or exclude each text and categorical column.
- **Duplicates** are removed before splitting, so the same row can't end up in both train and test.
- **Scaling** happens inside the Logistic Regression pipeline, so it is fit only on the training folds during CV.
- **Held-out test set (20%, stratified):** we use it only for the final evaluation. All tuning and
  feature selection use the training split.

## Deep learning comparison (Experiment 5)

Experiment 5 adds one deep learning method, a **character-level CNN** (`deep.CharCNNClassifier`). It reads
the URL string directly and learns its own features, so it needs no hand-engineering. Each character
is embedded, and parallel 1-D convolutions of width 3, 5 and 7 learn substring detectors (for example
`login`, `-secure`, `.xyz`). Global max pooling keeps each detector's strongest match anywhere in the URL.
Training uses Adam for up to 15 epochs, with early stopping on a 10% validation slice of the training set.

**Decision threshold.** The CNN's precision is far above its recall at the usual 0.5 cutoff on P(phishing),
and this project weighs recall. So after training, the CNN picks the cutoff that maximizes F1 on its
validation slice (never on the test set). The results table reports the CNN twice: at 0.5, like-for-like
with the other models, and at the validation-chosen threshold (`threshold` column).

To separate *input* from *method*, the experiment also trains a classical text baseline: TF-IDF
character 1–5-grams fed to Logistic Regression. All five models use the same stratified split:

| Model | Input | Family |
|-------|-------|--------|
| Logistic Regression, Decision Tree, Random Forest | engineered numeric features | classical |
| TF-IDF + Logistic Regression | URL text | classical |
| Char-CNN | URL text | deep learning |

**URL normalization.** In PhiUSIIL every legitimate URL starts with `https://www.`, and every URL that
ends in `/` is phishing. On raw URLs, a text model can score about 99% from those characters alone.
By default the text models therefore see URLs with the scheme, a leading `www.` and trailing slashes
removed (`deep.normalize_url`). The raw-URL scores are reported alongside to show the size of that shortcut.

Install note: `pip install -r requirements.txt` gets the CPU build of PyTorch, which is enough here.
With an NVIDIA GPU the CNN trains several times faster; the code uses it automatically if PyTorch has
CUDA. Pick the CUDA build that your driver supports (`nvidia-smi` shows the CUDA version), e.g. for CUDA 12.4:
`pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple`.

**Saved models.** Training each CNN takes about 25 minutes on CPU. The first run saves it to
`results/models/exp5_char_cnn_<mode>.pt` (gitignored, so each person trains once locally), and later runs
reload it in seconds. A saved model is reused only if the training data, split and CNN settings are
unchanged; otherwise it retrains automatically. Pass `--retrain` to force a fresh training run.

## Feature sets

Pick one with `load_split("full")` / `load_split("ablated")`, or change `config.FEATURE_SET`. Both use the
same rows and the same train/test split.

| Set | Features | Why |
|-----|----------|-----|
| `full` | all 50 | Comparable to the PhiUSIIL paper, but every model scores ~100% F1 |
| `ablated` | 20 URL-string features, without `URLSimilarityIndex` and `IsHTTPS` | First set where the models differ |

How the ablated set was chosen (5-fold CV on the training split only; the test set was not used):

- `URLSimilarityIndex` alone, with one threshold, separates the classes at 99.7% accuracy.
- Dropping it, or it plus the strongest page-content counts, barely helps: every model stays at 99.7–100% F1,
  because the remaining features overlap so much.
- Splitting by feature source does help. URL-string features without `URLSimilarityIndex` and `IsHTTPS`
  give LR / DT / RF F1 of 0.973 / 0.990 / 0.994 (LR recall 0.951). This is also a realistic scenario,
  classifying a link before loading the page, and it matches the input of the Experiment 5 text models.

**Caveat.** Every legitimate URL starts with `https://www.`, and the remaining URL features still
partly encode that prefix (a Random Forest predicts the prefix from them at 99.5% accuracy). Restricted
to URLs that start with `https://www.`, where the prefix gives nothing away, a Random Forest on the URL
features reaches only 0.83 F1. Report that subset as the hard evaluation; it is in line with the 0.87 F1
the Experiment 5 text models reach on normalized URLs.
`python -m experiments.error_analysis` runs this check on the tuned ablated models: F1 is 0.88 for
Logistic Regression, 0.74 for the Decision Tree and 0.84 for the Random Forest.

## Notes and caveats

- Published results on PhiUSIIL report near-perfect accuracy. The differences between classes come
  partly from how the data was collected (legitimate sites are mostly top-ranked homepages), so no
  feature list removes the shortcut completely. See "Feature sets" above.

## Reference

Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL
detection framework based on similarity index and incremental learning. *Computers & Security, 136*, 103545.
https://doi.org/10.1016/j.cose.2023.103545
