# AgriPak Farms: Low-Yield Risk Prediction

Machine learning pipeline that flags fields at risk of a low yield **before harvest**, so AgriPak Farms can act in time. This repository is built up week by week during a 7-week ML internship project.

**Status:** Week 1 complete (data loading and cleaning, reproducible split, Logistic Regression baseline, leakage scan).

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
│   └── leakage_report.csv    # feature-target correlations (generated)
├── src/
│   ├── load_and_clean.py     # load + clean raw data
│   ├── split_data.py         # stratified 80/20 split
│   ├── train_baseline.py     # Logistic Regression baseline
│   └── leakage_check.py      # correlation-based leakage scan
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

## License

See `LICENSE`.
