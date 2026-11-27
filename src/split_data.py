"""Create a reproducible, stratified 80/20 train-test split."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

CLEAN_PATH = Path("data/crop_data_clean.csv")
TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")

TARGET = "low_yield_risk"
TEST_SIZE = 0.2
RANDOM_SEED = 42


def split_data(df):
    return train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[TARGET],   # keep the 35% / 65% class ratio in both sets
        random_state=RANDOM_SEED,  # same split every time, for everyone
    )


if __name__ == "__main__":
    df = pd.read_csv(CLEAN_PATH)
    train_df, test_df = split_data(df)

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")
    print("Class 1 share in train:", round(train_df[TARGET].mean(), 4))
    print("Class 1 share in test: ", round(test_df[TARGET].mean(), 4))

