"""
train_model.py  –  PropSense model training
Usage:
    python generate_data.py   # once
    python train_model.py
"""

import numpy as np
import pandas as pd
from src.preprocessing import (
    load_data, engineer_features, encode_and_scale,
    CATEGORICAL_COLS, NUMERICAL_COLS, TARGET,
)
from src.model import (
    split_data, train_gradient_boosting, evaluate_model, save_artefacts,
)


def main():
    print("--- PropSense Model Training ---\n")

    print("[1/5] Loading data...")
    df = load_data("data/housing.csv")
    print(f"     {len(df)} rows. Median price: ${df[TARGET].median():,.0f}")

    print("[2/5] Engineering features...")
    df = engineer_features(df)

    print("[3/5] Encoding & scaling...")
    df_enc, encoders, scaler = encode_and_scale(df, fit=True)

    print("[4/5] Splitting and training Gradient Boosting (300 estimators)...")
    feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
    X = df_enc[feature_cols].values
    y = df[TARGET].values
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_gradient_boosting(X_train, y_train)

    print("[5/5] Evaluating and saving artefacts...")
    metrics = evaluate_model(model, X_test, y_test, feature_cols)
    save_artefacts(model, encoders, scaler, metrics)

    print("\n--- Results ---")
    print(f"  R²   : {metrics['r2']:.4f}")
    print(f"  MAE  : ${metrics['mae']:,}")
    print(f"  RMSE : ${metrics['rmse']:,}")
    print(f"  MAPE : {metrics['mape']}%")
    print("\nRun `python app.py` to start the app.")


if __name__ == "__main__":
    main()
