"""
src/preprocessing.py
Feature engineering and transformation pipeline for housing price data.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
import joblib
import os

CATEGORICAL_COLS = ["condition", "location_tier"]
NUMERICAL_COLS   = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "garage_spaces", "has_pool", "year_built",
    "house_age", "sqft_per_bedroom", "bath_bed_ratio",
]
TARGET = "price"

CONDITION_ORDER  = [["Poor", "Fair", "Good", "Excellent"]]
LOCATION_ORDER   = [["Entry-level", "Developing", "Established", "Premium"]]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["house_age"]        = 2024 - df["year_built"]
    df["sqft_per_bedroom"] = (df["sqft_living"] / df["bedrooms"].replace(0, 1)).round(1)
    df["bath_bed_ratio"]   = (df["bathrooms"] / df["bedrooms"].replace(0, 1)).round(2)
    return df


def encode_and_scale(df: pd.DataFrame, fit: bool = True,
                     encoders=None, scaler=None):
    df = df.copy()

    if fit:
        enc_condition = OrdinalEncoder(categories=CONDITION_ORDER)
        enc_location  = OrdinalEncoder(categories=LOCATION_ORDER)

        df["condition"]     = enc_condition.fit_transform(df[["condition"]])
        df["location_tier"] = enc_location.fit_transform(df[["location_tier"]])

        encoders = {"condition": enc_condition, "location_tier": enc_location}

        feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])

        return df, encoders, scaler

    else:
        df["condition"]     = encoders["condition"].transform(df[["condition"]])
        df["location_tier"] = encoders["location_tier"].transform(df[["location_tier"]])

        feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
        df[feature_cols] = scaler.transform(df[feature_cols])

        return df


def prepare_input(raw_dict: dict, encoders: dict, scaler) -> np.ndarray:
    df = pd.DataFrame([raw_dict])
    df = engineer_features(df)
    df = encode_and_scale(df, fit=False, encoders=encoders, scaler=scaler)
    feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
    return df[feature_cols].values
