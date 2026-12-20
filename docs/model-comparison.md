# Model comparison and design decisions

All numbers are offline estimates on `notebook/data.csv` (381,109 rows, 12.3% interested).
`Response = 1` means the customer said they are interested, not that they bought.
Seed 42 throughout.

## Why the earlier scores were higher

Earlier versions reported F1 above 0.9. That was a measurement error. SMOTEENN was
applied to the test set as well as the training set, which adds synthetic positive
rows until about half the test set is positive, and removes rows that are hard to
classify. Reproduce with `python scripts/reproduce_leakage.py`.

| Setup | Interested in test data | F1 | Precision | Recall |
|---|---|---|---|---|
| Old model, resampled test (the old claim) | 52.6% | 0.933 | 0.885 | 0.986 |
| Old model, real test | 12.3% | 0.425 | 0.276 | 0.932 |
| Current model, real test | 12.3% | 0.459 | 0.329 | 0.762 |
| Current model, resampled test (misleading) | 54.8% | 0.849 | 0.892 | 0.811 |
| Resample everything, then split (also wrong) | 51.9% | 0.932 | 0.884 | 0.986 |

The same old model falls from 0.933 to 0.425 when it meets real data. The test set
has to look like the customers the model will score.

- imbalanced-learn, the library that provides SMOTE, lists resampling before the split
  as a [common pitfall](https://imbalanced-learn.org/stable/common_pitfalls.html), notes
  that resampling the train and test partitions is equivalent, and says the model should
  be tested on the natural imbalanced dataset.
- scikit-learn: ["Test data should never be used to make choices about the model"](https://scikit-learn.org/stable/common_pitfalls.html).

## Candidates

5-fold cross-validation on the training rows, mean ± standard deviation
(`python scripts/compare_models.py`).

| Model | Average precision | ROC AUC | Best F1 | Top-10% precision | Brier (lower is better) |
|---|---|---|---|---|---|
| Logistic regression | 0.320 ± 0.004 | 0.836 ± 0.002 | 0.434 | 0.352 | 0.090 |
| Random forest | 0.367 ± 0.003 | 0.856 ± 0.002 | 0.457 | 0.393 | 0.087 |
| Gradient boosting, default | 0.367 ± 0.004 | 0.856 ± 0.002 | 0.459 | 0.393 | 0.087 |
| Gradient boosting, regularized | 0.372 ± 0.003 | 0.858 ± 0.002 | 0.460 | 0.397 | 0.087 |
| Regularized, class weights | 0.369 ± 0.003 | 0.857 ± 0.002 | 0.460 | 0.394 | 0.172 |
| **Regularized, 8 features (current)** | 0.371 ± 0.003 | 0.858 ± 0.002 | 0.460 | 0.396 | 0.087 |

XGBoost, LightGBM and CatBoost were also tried and reached about the same scores, so no
extra dependency was added. Best F1 picks the threshold on the scored fold, so it is an
upper bound.

## Hyperparameter tuning

`python scripts/tune_model.py`: 40 settings, one training part (60%), one validation part
(15%), and the test part (25%) scored once at the end.

| Test, 95,278 rows | Average precision | ROC AUC | F1 |
|---|---|---|---|
| Current settings | 0.3701 | 0.8583 | 0.459 |
| Best of 40 settings | 0.3702 | 0.8582 | 0.459 |

The gain is 0.0002 with a 95% range of -0.0012 to 0.0017, so the settings were not changed.
Learning rates from 0.01 to 0.1 reach the same lowest validation loss (0.2645); a lower rate
only needs more trees.

For the age groups that are rarely called, giving their interested customers 3 times the
weight found 10% fewer interested customers in total, and one model per age group scored
lower (0.372 against 0.376 on validation). Inside the youngest group the model already
ranks well (ROC AUC 0.90), so the fix is in the call list:
`score_customers.py --calls N --min-share 0.05`.

## Model against a simple rule

The rule: contact customers who are not insured and have had vehicle damage
(48% of customers, 98% of the interested ones). Cross-validation on training rows.

| Customers contacted | Model finds | Rule finds |
|---|---|---|
| 10% | 32% | 20% |
| 20% | 58% | 41% |
| 28% | 75% | 57% |
| 48% | 98% | 98% |

The model matters when the call budget is smaller than the rule group. Inside that group
its ROC AUC is 0.67.

## Design decisions

| Decision | Why |
|---|---|
| No resampling, no class weights | Both distort probabilities; class weights doubled the Brier score. |
| Threshold tuned by cross-validation | With 12% positives, the default 0.5 answers "no" for almost everyone. scikit-learn warns [not to tune it on the data that trained the classifier](https://scikit-learn.org/stable/modules/classification_threshold.html). |
| Judge by average precision, ROC AUC, recall and lift | Always answering "no" scores 88% accuracy and finds nobody. |
| Gender, Vintage, Driving License unused | Removing them changed ROC AUC by 0.0002. The app still collects them because models saved earlier need all eleven columns. |
| Engineered features not added | Interactions, frequency counts, group aggregates, bins and target encoding did not improve cross-validation. |
| No synthetic training data | Real plus synthetic rows scored no better than real rows (average precision 0.368 against 0.371). |
| Promotion fails closed | Both models score the same rows. The new one needs a better average precision even at the low end of the 95% range (paired bootstrap); an error never counts as "no current model". |
| Fixed test set | A customer's own values decide train or test, so the current model is never scored on rows it trained on, also after the data grows. |

## Results by group

Test rows, current model.

| Group | Customers | Interest rate | Contacted | Interested found |
|---|---|---|---|---|
| Female | 43,713 | 10.2% | 23.6% | 75.0% |
| Male | 51,565 | 14.0% | 32.4% | 76.9% |
| Age 25 or under | 28,589 | 3.5% | 1.5% | 11.4% |
| Age 26-35 | 18,253 | 11.2% | 25.8% | 86.4% |
| Age 36-50 | 26,324 | 21.4% | 62.0% | 95.4% |
| Age 51-65 | 15,071 | 16.2% | 36.1% | 65.7% |
| Over 65 | 7,041 | 8.1% | 2.3% | 7.9% |

Gender is not a model input, yet the contact rates still differ, because other columns
carry related information. A real insurer would need a legal and fairness review.

## Scaling and monitoring (planned, not built)

- Run two or more stateless API containers behind a load balancer, and run training as a
  separate scheduled job.
- Watch latency, errors, input drift (PSI) and the share of predicted "yes". Recheck
  quality when real outcomes arrive. A drift alert starts a review, not an automatic
  deployment.
