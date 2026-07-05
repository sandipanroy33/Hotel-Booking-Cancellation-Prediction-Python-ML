"""
data_preprocessing.py
-----------------------
Loads and preprocesses the INN Hotels booking dataset:
- Converts the target variable (booking_status) to numeric
- Drops the Booking_ID identifier column
- Drops arrival_date and arrival_year (not used for modeling)
- Encodes categorical variables via one-hot encoding
- Splits data into train/test sets

Usage:
    python scripts/data_preprocessing.py
Reads:  data/INNHotelsGroup.csv
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("data", "INNHotelsGroup.csv")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the raw hotel booking dataset."""
    return pd.read_csv(path)


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convert booking_status to numeric (Canceled -> 1, Not_Canceled -> 0)."""
    df["booking_status"] = df["booking_status"].replace(
        {"Canceled": 1, "Not_Canceled": 0}
    ).astype(int)
    return df


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifier and low-value columns for modeling."""
    df = df.drop(["Booking_ID"], axis=1)
    df = df.drop(["arrival_date", "arrival_year"], axis=1)
    return df


def build_feature_matrix(df: pd.DataFrame):
    """Split into X (with intercept + one-hot encoded categoricals) and y."""
    X = df.drop(["booking_status"], axis=1)
    y = df["booking_status"]

    # add intercept
    X = sm.add_constant(X)

    # one-hot encode categorical columns
    X = pd.get_dummies(
        X, columns=X.select_dtypes(include=["object", "category"]).columns,
        drop_first=True,
    )
    X = X.astype(float)

    return X, y


def train_test_split_data(X, y, test_size: float = 0.3, random_state: int = 1):
    """70/30 train/test split, matching the original analysis."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def main():
    df = load_data()
    print(f"Loaded raw data: {df.shape[0]} rows, {df.shape[1]} columns")

    df = encode_target(df)
    df = drop_unused_columns(df)
    print(f"After preprocessing: {df.shape[0]} rows, {df.shape[1]} columns")

    X, y = build_feature_matrix(df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    print(f"Train rows: {X_train.shape[0]} | Test rows: {X_test.shape[0]}")
    print("Class balance (train):")
    print(y_train.value_counts(normalize=True))

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    main()
