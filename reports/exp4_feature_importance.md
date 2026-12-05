Experiment 4: Which features matter most?
On the full feature set, the models rely almost only on URLSimilarityIndex. On the 20 URL features, they rely mostly on the share of letters in the URL (LetterRatioInURL), the share of special characters (SpacialCharRatioInURL) and the number of letters (NoOfLettersInURL).

What we did:
We looked inside the tuned models from Experiment 3 and asked which features they use most. We did this three ways, on both the full set (50 features) and the ablated set (20 URL features):

Random Forest impurity: how much each feature helps the trees split phishing from legitimate sites.
Permutation importance: we shuffle one feature's values on the test set and see how much F1 drops. A big drop means the model needs that feature.
Logistic Regression coefficients: how strongly each feature pushes the answer toward phishing (positive) or legitimate (negative).
We also printed the top rules of the Decision Tree, and checked whether the three methods agree. We measure agreement with the Spearman correlation, where 1 means the same order.

Results
Feature set	Top feature (permutation)	F1 drop when shuffled	Top 3 by impurity	Do the methods agree? (Spearman)
Full	URLSimilarityIndex	0.251	URLSimilarityIndex, NoOfExternalRef, LineOfCode	0.48 (impurity vs permutation)
Ablated	LetterRatioInURL	0.323	LetterRatioInURL, NoOfOtherSpecialCharsInURL, URLLength	0.90 (impurity vs permutation)
On the full set, shuffling URLSimilarityIndex drops F1 by 0.251. Shuffling any other feature drops it by at most 0.0002. The models already score about 100% F1, and this one feature carries almost all of it. The forest's impurity score still gives credit to NoOfExternalRef and LineOfCode, but shuffling them changes nothing, so the model does not need them.

The ablated set is the useful one. Shuffling LetterRatioInURL drops F1 by 0.323, SpacialCharRatioInURL by 0.255 and NoOfLettersInURL by 0.170. The impurity and permutation rankings agree (Spearman 0.90). Logistic Regression agrees with neither (0.27 and 0.18). The reason is that URL length, the number of letters and the number of digits move together, so Logistic Regression gives them huge opposite coefficients that cancel out (NoOfLettersInURL +367, URLLength -349). Its coefficients should not be read one by one. The Decision Tree's first split is on NoOfOtherSpecialCharsInURL (at most 2 special characters), then on the digit ratio.

Source: results/tables/exp4_feature_importance.csv, results/tables/exp4_method_agreement.csv, tree rules in results/tables/exp4_tree_rules_<set>.txt. Figures are in results/figures/exp4/.

Things to keep in mind
Features that are alike share credit, such as URL character counts and their ratios. A low score does not mean a feature is useless.
Importance shows what the model uses, not what causes phishing.
The ablated features partly give away the https://www. prefix that every legitimate URL has (a Random Forest can predict the prefix from them 99.5% of the time). A top feature may just be a stand-in for that prefix.
