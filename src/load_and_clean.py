"""Load and clean the AgriPak crop dataset."""
from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/crop_data.csv")
CLEAN_PATH = Path("data/crop_data_clean.csv")

TARGET = "low_yield_risk"
CATEGORICAL = ["region", "soil_type", "crop", "weather_condition"]
NUMERIC = ["rainfall_mm", "temperature_c", "days_to_harvest"]
BINARY = ["fertilizer_used", "irrigation_used", TARGET]


def load_data(path=RAW_PATH):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()
    log = {"rows_in": len(df)}

    # 1. Text columns: strip spaces and unify capitalisation
    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.strip().str.title()

    # 2. Fix data types
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in BINARY:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Missing values
    log["missing_before"] = int(df.isnull().sum().sum())
    df = df.dropna(subset=[TARGET])  # a row without a label is unusable
    # Feature imputation is NOT done here (see README): it must be fitted
    # on the training set only, so it lives inside the model pipeline.

    # 4. Duplicates
    log["duplicates_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # 5. Cast binary columns to int (only safe once NaNs are handled)
    for col in BINARY:
        if df[col].notnull().all():
            df[col] = df[col].astype(int)

    log["rows_out"] = len(df)
    return df, log


if __name__ == "__main__":
    raw = load_data()
    clean, log = clean_data(raw)
    clean.to_csv(CLEAN_PATH, index=False)
    print(log)
    print(f"Saved cleaned data to {CLEAN_PATH}")
