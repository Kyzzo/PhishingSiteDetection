# Discussion and Conclusion

## Main finding

Choosing the features mattered more than choosing the model because every model scored almost perfectly on all 50 features and only the 20 URL features showed real differences between them.

## What we found

With all 50 features every model scored 0.9999 F1 or higher so we could not tell them apart.

With only the 20 URL features the models did differ and tuning changed which one came out on top:

| Model | F1 (default to tuned) | Missed phishing sites (default to tuned) |
| --- | --- | --- |
| Logistic Regression | 0.980 to **0.997** | 715 to 102 |
| Decision Tree | 0.990 to 0.992 | 187 to 137 |
| Random Forest | 0.995 to 0.996 | 94 to 106 |

Tuning helped Logistic Regression the most while the Decision Tree and the Random Forest barely changed.

The models also relied on very few features. With all 50 features they depended on one feature called `URLSimilarityIndex` and with the 20 URL features they depended mostly on the share of letters and special characters in the URL.

## Why these scores are too good

Every legitimate URL in the data starts with `https://www.` and the URL features partly give that away so the models can score highly without learning much about phishing. When we tested only URLs that all start with `https://www.` the tuned Random Forest scored just 0.84 F1, Logistic Regression 0.88 and the Decision Tree 0.74. Experiment 5 showed the same problem because text models scored about 0.997 on raw URLs but only about 0.87 once the prefix was removed and the deep learning model did no better than the simple one.

A realistic score for a detector that only sees the URL is therefore about 0.84 to 0.88 F1 for the better models.

## Limits

Most legitimate sites in the data are top-ranked homepages so the shortcut cannot be fully removed. We also used one train and test split on one dataset and the tuning search used only 30% of the training data.

## Conclusion

Near-perfect scores on this dataset come from features that give the answer away and once that shortcut no longer helped the better models dropped to about 0.84 to 0.88 F1 and the Decision Tree to 0.74 while deep learning did not beat a simple baseline. A phishing detector built on this dataset should be judged on the harder test and not on the headline score.
