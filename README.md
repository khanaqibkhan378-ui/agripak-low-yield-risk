# AgriPak Farms: Low-Yield Risk Prediction

Machine learning pipeline that flags fields at risk of a low yield **before harvest**, so AgriPak Farms can act in time. This repository is built up week by week during a 7-week ML internship project.

**Status:** Week 1 complete (data loading and cleaning, reproducible split, Logistic Regression baseline, leakage scan). Week 2 complete (cross-validated comparison of six models, project model selected).

## Repository structure

```
agripak-low-yield-risk/
├── README.md
├── LICENSE
├── .gitignore
├── data/
│   ├── crop_data.csv         # raw dataset
│   ├── crop_data_clean.csv   # cleaned dataset (generated)
│   ├── train.csv             # 80% training split (generated)
│   └── test.csv              # 20% test split (generated)
├── results/
│   ├── baseline_metrics.json # baseline test scores (generated)
│   ├── leakage_report.csv    # feature-target correlations (generated)
│   └── model_comparison.csv  # CV and test scores for all models (generated)
├── src/
│   ├── load_and_clean.py     # load + clean raw data
│   ├── split_data.py         # stratified 80/20 split
│   ├── train_baseline.py     # Logistic Regression baseline
│   ├── leakage_check.py      # correlation-based leakage scan
│   └── compare_models.py     # stratified 5-fold CV model comparison
└── notebooks/
```

## Dataset

`crop_data.csv`: 50,000 rows, 10 columns.

| Column | Type | Description |
|---|---|---|
| `region`, `soil_type`, `crop`, `weather_condition` | categorical | Field and season descriptors |
| `rainfall_mm`, `temperature_c`, `days_to_harvest` | numeric | Season measurements and planned harvest time |
| `fertilizer_used`, `irrigation_used` | binary (0/1) | Farm management decisions |
| `low_yield_risk` | binary (0/1) | **Target**: 1 = field at risk of low yield |

The target is imbalanced: 35% class 1 (17,500 rows) and 65% class 0 (32,500 rows).

## How to run the pipeline

Run every command from the repository root, in this order.

```bash
pip install pandas scikit-learn

python src/load_and_clean.py     # data/crop_data.csv -> data/crop_data_clean.csv
python src/split_data.py         # -> data/train.csv, data/test.csv
python src/train_baseline.py     # prints scores, writes results/baseline_metrics.json
python src/leakage_check.py      # prints correlations, writes results/leakage_report.csv
python src/compare_models.py    # CV + test comparison, writes results/model_comparison.csv
```

## Cleaning decisions

1. **Missing values:** checked every column and found **0 missing values**, so no imputation was needed on the raw data. Rows with a missing target would be dropped (none exist). Imputation of features is *not* done in the cleaning script; it is part of the model pipeline (see below) so that it is fitted on the training set only and cannot leak test information.
2. **Duplicates:** checked for duplicate rows and found **0**. The script still removes duplicates if present.
3. **Text columns:** whitespace is stripped and capitalisation is unified, so that variants like `north` and `North` are not treated as different categories.
4. **Data types:** numeric columns are converted to numbers, and binary columns (`fertilizer_used`, `irrigation_used`, `low_yield_risk`) are stored as integers 0/1.
5. **Encoding and scaling:** categorical columns are one-hot encoded and numeric columns standardised inside the model pipeline (`train_baseline.py`), not in the cleaning step.

## Train-test split

- 80% train (40,000 rows) / 20% test (10,000 rows).
- **Stratified** on `low_yield_risk`, so both sets keep the same class ratio (35% class 1).
- **Fixed seed** `random_state=42`, so anyone running `split_data.py` gets the identical split.
- The test set is not used for any decision except the final evaluation.

## Baseline model

Logistic Regression (`max_iter=1000`) inside a scikit-learn `Pipeline`: most-frequent imputation and one-hot encoding for categorical columns, median imputation and standard scaling for numeric columns. All preprocessing is fitted on the training set only.

**Test-set results** (class 1 = at risk is the positive class):

| Metric | Score |
|---|---|
| Accuracy | 0.9187 |
| Precision | 0.8884 |
| Recall | 0.8780 |
| F1 | 0.8832 |

Confusion matrix (rows = actual, columns = predicted):

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | 6114 | 386 |
| **Actual 1** | 427 | 3073 |

Interpretation: of the fields the model flags as at risk, about 89% really are (precision), and it catches about 88% of the truly at-risk fields (recall). The 427 missed at-risk fields are the costly error for AgriPak, since no action would be taken on them.

## Leakage report

**Method.** I computed the Pearson correlation of every feature with `low_yield_risk` on the **training set** (categorical columns one-hot encoded) and flagged any feature with |r| > 0.9.

**Result: no feature was flagged.** The strongest correlations were:

| Feature | Correlation with target |
|---|---|
| `rainfall_mm` | -0.637 |
| `fertilizer_used` | -0.336 |
| `irrigation_used` | -0.265 |
| `temperature_c` | -0.067 |
| `days_to_harvest` | 0.000 |
| all one-hot categorical columns | |r| < 0.011 |

**Judgement per column.** `rainfall_mm` is the strongest predictor, but at |r| = 0.64 it is well below the threshold, and it is a genuine predictor: rainfall drives crop yield and is observable during the season. Fertilizer and irrigation are farm decisions made before harvest, so they are genuine as well. I also reviewed every column manually using the question "would this value be known before harvest?" and found no column that is recorded after harvest and no copy of the target (such as an actual-yield column).

**Assumptions and limitations.**
- `rainfall_mm`, `temperature_c` and `weather_condition` are treated as season observations or forecasts available before harvest. If they were measured through the end of the season, the model's use date would need to be fixed accordingly.
- `days_to_harvest` is assumed to be the *planned* time to harvest, not the actual date.
- Pearson correlation only detects linear relationships, so non-linear leakage would not be caught by this scan. The manual column review is the second line of defence.
- The baseline score of about 92% is consistent with these correlations and shows no sign of a leaked column.

## Week 2: Model comparison with cross-validation

**Setup.** Six scikit-learn models were compared on the same train/test split as Week 1. Every model sits in the same pipeline (imputation, one-hot encoding, scaling), so preprocessing is refitted inside each CV fold and cannot leak validation data. Evaluation used **stratified 5-fold cross-validation on the training set only** (`shuffle=True`, `random_state=42`). The test set was scored once per model, after fitting on the full training set, and was **not** used to choose the model.

Models: Logistic Regression, Decision Tree, Random Forest (100 trees), Gradient Boosting, Linear SVM (`LinearSVC`), KNN. All use default settings except iteration limits and the random seed; no hyperparameter tuning was done. `LinearSVC` was used instead of the RBF-kernel `SVC` because the RBF version scales poorly to 40,000 rows.

CV values are mean ± standard deviation over the 5 folds (NumPy standard deviation, dividing by n).

| Model | CV accuracy | CV precision | CV recall | CV F1 | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.9208 ± 0.0025 | 0.8935 ± 0.0033 | 0.8785 ± 0.0073 | 0.8859 ± 0.0039 | 0.9187 | 0.8884 | 0.8780 | 0.8832 |
| Decision Tree | 0.8829 ± 0.0042 | 0.8294 ± 0.0039 | 0.8379 ± 0.0134 | 0.8336 ± 0.0071 | 0.8828 | 0.8248 | 0.8446 | 0.8346 |
| Random Forest | 0.9152 ± 0.0033 | 0.8925 ± 0.0041 | 0.8613 ± 0.0082 | 0.8766 ± 0.0051 | 0.9169 | 0.8926 | 0.8669 | 0.8795 |
| Gradient Boosting | 0.9193 ± 0.0024 | 0.8886 ± 0.0062 | 0.8799 ± 0.0070 | 0.8842 ± 0.0034 | 0.9183 | 0.8872 | 0.8783 | 0.8827 |
| Linear SVM | 0.9210 ± 0.0026 | 0.8948 ± 0.0035 | 0.8774 ± 0.0075 | 0.8860 ± 0.0041 | 0.9194 | 0.8909 | 0.8771 | 0.8840 |
| KNN | 0.8858 ± 0.0019 | 0.8539 ± 0.0042 | 0.8129 ± 0.0044 | 0.8329 ± 0.0028 | 0.8850 | 0.8468 | 0.8197 | 0.8330 |

The full table is saved in `results/model_comparison.csv`.

### CV versus test scores

For every model the CV mean and the test score agree closely (differences below one percentage point; the largest, about 0.7 points, is Decision Tree and KNN recall, which are the least stable models). No model shows a strong disagreement. This is expected here: the dataset is large (10,000 test rows), the split is random and stratified, and all preprocessing is fitted inside the pipeline. The test score is often slightly above or below the CV mean because the final model trains on 40,000 rows while each CV model trains on 32,000.

### Selected model: Logistic Regression

**Which metric mattered most.** For AgriPak, a **missed low-yield field** (false negative) means no action is taken and the yield loss cannot be recovered after harvest. A **false alarm** (false positive) costs an unnecessary inspection or input on a field that was fine, which is a smaller and recoverable cost. Recall is therefore the primary metric, with F1 as the balancing check so that the model does not buy recall by flagging every field.

**Why Logistic Regression.** Its CV recall (0.8785 ± 0.0073) is at the top group and nominally higher than Linear SVM (0.8774), and its CV F1 (0.8859) is tied for best. CV and test scores agree closely (recall 0.8785 vs 0.8780, F1 0.8859 vs 0.8832). Beyond the scores, it is the most practical choice among the tied models:
- It outputs **probabilities**, so each field gets a risk score and the decision threshold can later be lowered to catch more at-risk fields (a direct lever on recall). `LinearSVC` gives only a decision score.
- Its coefficients are easy to read and explain to the farm.
- It is fast, simple and stable (small fold-to-fold standard deviations).

**Honest caveats.**
- The top models (Logistic Regression, Linear SVM, Gradient Boosting) differ by far less than one standard deviation on every metric, so they are statistically tied. The recall difference between Logistic Regression and Linear SVM is about 0.001, far smaller than the fold-to-fold std of about 0.007, so recall alone does not prove Logistic Regression is better. Gradient Boosting has the nominally highest CV recall (0.8799), also within noise. Logistic Regression was chosen among tied models for the practical reasons above.
- A simple linear model matching the more flexible Gradient Boosting and Random Forest suggests the relationships in this data are mostly linear.
- About 12% of truly at-risk fields are still missed (test recall 0.878). Improving recall, for example by adjusting the decision threshold, is a later step.
- Scores come from default hyperparameters. No tuning was done this week.

## License

See `LICENSE`.
