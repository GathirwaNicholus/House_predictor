"""
src/model.py
Training, evaluation, and persistence for the housing price regressor.
"""

import json, os, numpy as np, joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)

MODELS_DIR = "models"


def split_data(X, y, test_size=0.2, random_state=99):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_gradient_boosting(X_train, y_train):
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.08,
        max_depth=5,
        min_samples_split=8,
        subsample=0.85,
        random_state=99,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, feature_names):
    y_pred = model.predict(X_test)

    mae  = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2   = float(r2_score(y_test, y_pred))
    mape = float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100)

    # Prediction vs actual (sample 120 points for scatter chart)
    idx = np.random.choice(len(y_test), min(120, len(y_test)), replace=False)
    scatter = {
        "actual":    [round(float(v)) for v in y_test[idx]],
        "predicted": [round(float(v)) for v in y_pred[idx]],
    }

    # Residuals distribution (20 buckets)
    residuals = y_pred - y_test
    hist_counts, hist_edges = np.histogram(residuals, bins=20)
    residual_hist = {
        "counts": hist_counts.tolist(),
        "edges":  [round(float(e)) for e in hist_edges.tolist()],
    }

    # Price range breakdown — RMSE per bucket
    buckets = ["<200k", "200k–400k", "400k–600k", "600k–900k", "900k+"]
    bounds  = [0, 200_000, 400_000, 600_000, 900_000, 1e9]
    bucket_rmse = []
    for lo, hi in zip(bounds, bounds[1:]):
        mask = (y_test >= lo) & (y_test < hi)
        if mask.sum() > 0:
            bucket_rmse.append(round(float(np.sqrt(mean_squared_error(
                y_test[mask], y_pred[mask])))))
        else:
            bucket_rmse.append(0)

    # Feature importances
    importances = model.feature_importances_
    feat_imp = sorted(
        zip(feature_names, importances.tolist()),
        key=lambda x: x[1], reverse=True
    )[:12]

    metrics = {
        "mae":          round(mae),
        "rmse":         round(rmse),
        "r2":           round(r2, 4),
        "mape":         round(mape, 2),
        "test_size":    len(y_test),
        "median_price": round(float(np.median(y_test))),
        "scatter":      scatter,
        "residual_hist": residual_hist,
        "bucket_rmse":  {"labels": buckets, "values": bucket_rmse},
        "feature_importances": feat_imp,
    }
    return metrics


def save_artefacts(model, encoders, scaler, metrics):
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model,    os.path.join(MODELS_DIR, "model.pkl"))
    joblib.dump(encoders, os.path.join(MODELS_DIR, "encoders.pkl"))
    joblib.dump(scaler,   os.path.join(MODELS_DIR, "scaler.pkl"))
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Artefacts saved to ./{MODELS_DIR}/")


def load_artefacts():
    model    = joblib.load(os.path.join(MODELS_DIR, "model.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    scaler   = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    with open(os.path.join(MODELS_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    return model, encoders, scaler, metrics
