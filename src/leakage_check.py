"""Leakage sanity check: feature-target correlation on the training set."""
from pathlib import Path
import pandas as pd

TRAIN_PATH = Path("data/train.csv")
REPORT_PATH = Path("results/leakage_report.csv")

TARGET = "low_yield_risk"
CATEGORICAL = ["region", "soil_type", "crop", "weather_condition"]
THRESHOLD = 0.9


if __name__ == "__main__":
    train = pd.read_csv(TRAIN_PATH)

    # Categorical columns must be numbers before correlation works
    encoded = pd.get_dummies(train, columns=CATEGORICAL, dtype=int)

    corr = encoded.corr()[TARGET].drop(TARGET)
    report = (pd.DataFrame({"correlation": corr, "abs_correlation": corr.abs()})
                .sort_values("abs_correlation", ascending=False))

    print(report.head(10).round(4))
    flagged = report[report["abs_correlation"] > THRESHOLD]

    if flagged.empty:
        print(f"\nNo feature has |correlation| above {THRESHOLD}.")
    else:
        print(f"\nFLAGGED (|correlation| > {THRESHOLD}):")
        print(flagged.round(4))

    REPORT_PATH.parent.mkdir(exist_ok=True)
    report.to_csv(REPORT_PATH)
    print(f"Full report saved to {REPORT_PATH}")