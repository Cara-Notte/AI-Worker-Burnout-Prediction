# Methodology

Full detail behind the summary in the [README](../README.md).

## Evaluation method

1. Strip categorical whitespace, normalize blank strings, remove exact duplicate records, and drop nonfinite/missing targets. Conflicting employee IDs raise an error rather than being silently discarded.
2. Retain extreme observations. No target-based filtering or data-derived IQR thresholds are used.
3. Exclude `employee_id`, the target, and `attrition_risk`. The construction of `attrition_risk` is unknown; exclusion is a precaution against possible outcome-derived leakage, not proof that leakage occurs.
4. Split raw features into **1,200 training / 300 test records**, using `random_state=42`.
5. Fit median numerical imputation, standard scaling, categorical mode imputation, and one-hot encoding inside each model's `Pipeline`. One category is dropped per field to avoid redundant dummy columns; unseen categories are handled without fitting on test data.
6. Compare models using a shared **five-fold shuffled KFold on the training split only**, with seed 42. All three metrics are calculated in one `cross_validate` call per model.
7. Select the model with the lowest mean CV RMSE, then fit on the full training split. Report test metrics for all models without selecting or tuning on test performance.
8. Inspect prediction plots, residuals, and permutation importance of the CV-selected model. Importance is descriptive; it is not used to change the model after viewing the test set.

Tree settings retain the original experiment's depth, leaf-size, and forest-size choices. No hyperparameter search was added. All categorical predictors, including potentially ordinal fields, are one-hot encoded because a validated ordering/data dictionary is unavailable. Numerical scaling is applied consistently across pipelines, although trees do not require it.

This pipeline follows [scikit-learn's guidance on data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

## Feature-set comparison

Linear Regression is refit on four sets of inputs, using the same five training folds as the model comparison.

- **All features:** the 18 predictors used in the main experiment.
- **Forward-selected:** features are added one at a time, each time taking the one that lowers inner five-fold CV RMSE the most. Selection stops when the best remaining feature improves RMSE by less than 1%.
- **Without satisfaction**, and **without satisfaction and productivity:** checks for predictors that may partly measure burnout.

Forward selection runs again inside each outer training fold (nested cross-validation), so its CV score includes the cost of choosing features. All five folds, and the full training split, chose the same three. The 1% threshold was fixed in advance of the nested run, but the three features had already stood out in the earlier permutation importance chart, which uses test data. The study is therefore exploratory rather than confirmatory.

| Feature set | Features | CV RMSE | CV R² | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| Forward-selected | 3 | 7.155 ± 0.360 | 0.608 ± 0.036 | 6.619 | 0.660 |
| All features | 18 | 7.361 ± 0.337 | 0.585 ± 0.028 | 6.665 | 0.655 |
| Without satisfaction | 17 | 8.402 ± 0.579 | 0.459 ± 0.058 | 7.530 | 0.560 |
| Without satisfaction, productivity | 16 | 8.401 ± 0.580 | 0.460 ± 0.058 | 7.528 | 0.560 |

The gap between 3 and 18 features is smaller than the spread between folds, so read it as "15 features add nothing measurable", not as proof that the smaller model is better.

## Reading the numbers

- CV values are the mean ± sample standard deviation across five training folds. This spread is not a confidence interval.
- Decision Tree training R² was 0.823 against a test R² of 0.347, which indicates overfitting.
- Permutation importance is the drop in test R² when one original feature is shuffled (10 repeats, seed 42). Correlated predictors can share importance.
- Timings in `reports/model_metrics.csv` come from a single machine and are not portable benchmarks.

## Changes from the first version

The old notebook reported Linear Regression test R² 0.629. It used full-data preprocessing, label encoding, target-inclusive outlier removal, a different retained sample, and an outcome-like predictor. The new results replace those figures; the change cannot be attributed to any single correction.

- Preprocessing is fit within training splits and CV folds.
- Categories are one-hot encoded instead of given arbitrary number labels.
- Extreme values are kept instead of being filtered by IQR.
- `attrition_risk` is excluded as a precaution.
- A mean baseline was added.

## Reproducibility

- `reports/experiment.json` records package versions, the dataset SHA-256, a fingerprint of the split, the feature list, and the cleaning audit.
- The notebook uses the same functions as `burnout.py` and checks that its results match the published ones.
- `.gitattributes` stops Git from changing the dataset's line endings, so its SHA-256 matches on every operating system.
