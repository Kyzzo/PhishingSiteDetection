# Experiment 4: Which features matter most?

**Short answer:** With all 50 features, the models rely on just one: `URLSimilarityIndex`. With only the 20 URL
features, they rely mostly on how many letters and special characters the URL has.

## What we did

We looked inside the tuned models from Experiment 3 and checked which features they use most. We used three
methods:

- **Random Forest impurity:** how often the trees split on a feature.
- **Permutation importance:** we shuffle one feature on the test set and see how much F1 drops. A big drop means
  the model needs that feature.
- **Logistic Regression coefficients:** how strongly a feature pushes toward phishing or legitimate.

We also checked whether the methods agree, using the Spearman correlation (1 means the same order).

## Results

| Feature set | Most important feature | F1 drop when shuffled | Methods agree? |
| --- | --- | --- | --- |
| Full (50 features) | `URLSimilarityIndex` | 0.251 | Partly (0.48) |
| Ablated (20 URL features) | `LetterRatioInURL` | 0.323 | Yes (0.90) |

**Full set.** Shuffling `URLSimilarityIndex` drops F1 by 0.251. Shuffling any other feature drops it by 0.0002
or less. One feature does almost all the work, which is why every model scores about 100%.

**Ablated set.** The three most important features are:

1. `LetterRatioInURL` (F1 drop 0.323)
2. `SpacialCharRatioInURL` (0.255)
3. `NoOfLettersInURL` (0.170)

The Random Forest's two rankings agree (0.90). Logistic Regression does not agree with them (0.27 and 0.18),
because URL length, letter count and digit count overlap. It gives them large opposite coefficients that cancel
out, so we do not read its coefficients one by one. The Decision Tree first splits on the number of special
characters in the URL.

Files: `results/tables/exp4_feature_importance.csv`, `exp4_method_agreement.csv`, and figures in
`results/figures/exp4/`.

## Keep in mind

- Features that are alike share credit, so a low score does not mean a feature is useless.
- Importance shows what the model uses, not what causes phishing.
- The top URL features may partly stand in for the `https://www.` prefix that every legitimate URL has.
