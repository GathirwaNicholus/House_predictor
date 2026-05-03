"""
app.py  –  PropSense Flask Application
"""

import os, json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from src.model import load_artefacts
from src.preprocessing import (
    load_data, engineer_features, prepare_input,
    CATEGORICAL_COLS, NUMERICAL_COLS,
)

app = Flask(__name__)

model, encoders, scaler, metrics = load_artefacts()

_df = None
def get_df():
    global _df
    if _df is None:
        _df = engineer_features(load_data("data/housing.csv"))
    return _df


def _f(val, default=0.0):
    try:
        return float(val) if val not in (None, "") else default
    except (ValueError, TypeError):
        return default

def _i(val, default=0):
    try:
        return int(val) if val not in (None, "") else default
    except (ValueError, TypeError):
        return default


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    df = get_df()
    summary = {
        "total_properties":  len(df),
        "median_price":      f"{df['price'].median():,.0f}",
        "avg_sqft":          f"{df['sqft_living'].mean():,.0f}",
        "avg_bedrooms":      round(df["bedrooms"].mean(), 1),
        "r2":                metrics["r2"],
        "mae":               f"{metrics['mae']:,}",
        "mape":              metrics["mape"],
        "rmse":              f"{metrics['rmse']:,}",
    }
    return render_template("index.html", summary=summary)


@app.route("/dashboard")
def dashboard():
    df = get_df()

    # Median price by location tier
    loc_price = (
        df.groupby("location_tier")["price"]
        .median().round(-3).astype(int).to_dict()
    )
    loc_order = ["Entry-level", "Developing", "Established", "Premium"]
    loc_price_ordered = {k: int(loc_price.get(k, 0)) for k in loc_order}

    # Median price by condition
    cond_price = (
        df.groupby("condition")["price"]
        .median().round(-3).astype(int).to_dict()
    )
    cond_order = ["Poor", "Fair", "Good", "Excellent"]
    cond_price_ordered = {k: int(cond_price.get(k, 0)) for k in cond_order}

    # Sqft vs price (sample 200 for scatter)
    sample = df.sample(200, random_state=1)
    sqft_scatter = {
        "sqft":  sample["sqft_living"].tolist(),
        "price": sample["price"].tolist(),
        "tier":  sample["location_tier"].tolist(),
    }

    # Price distribution histogram
    counts, edges = np.histogram(df["price"], bins=18,
                                 range=(0, 1_200_000))
    price_hist = {
        "counts": counts.tolist(),
        "edges":  [int(e) for e in edges.tolist()],
    }

    chart_data = {
        "loc_price":    loc_price_ordered,
        "cond_price":   cond_price_ordered,
        "sqft_scatter": sqft_scatter,
        "price_hist":   price_hist,
        "scatter":      metrics["scatter"],
        "residual_hist": metrics["residual_hist"],
        "bucket_rmse":  metrics["bucket_rmse"],
        "feat_imp":     metrics["feature_importances"],
    }

    return render_template("dashboard.html",
                           metrics=metrics,
                           chart_data=json.dumps(chart_data))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result   = None
    form_data = {}
    error    = None

    if request.method == "POST":
        form_data = request.form.to_dict()
        try:
            raw = {
                "bedrooms":      _i(form_data.get("bedrooms"),      3),
                "bathrooms":     _f(form_data.get("bathrooms"),     2.0),
                "sqft_living":   _i(form_data.get("sqft_living"),   1500),
                "sqft_lot":      _i(form_data.get("sqft_lot"),      5000),
                "floors":        _i(form_data.get("floors"),        1),
                "condition":     form_data.get("condition",         "Good"),
                "garage_spaces": _i(form_data.get("garage_spaces"), 1),
                "has_pool":      _i(form_data.get("has_pool"),      0),
                "year_built":    _i(form_data.get("year_built"),    1995),
                "location_tier": form_data.get("location_tier",    "Established"),
            }

            X = prepare_input(raw, encoders, scaler)
            price = float(model.predict(X)[0])
            price = max(50_000, round(price / 1000) * 1000)

            # Confidence band: ±MAPE
            mape_frac = metrics["mape"] / 100
            low  = round(price * (1 - mape_frac) / 1000) * 1000
            high = round(price * (1 + mape_frac) / 1000) * 1000

            result = {
                "price":      f"{price:,.0f}",
                "price_low":  f"{low:,.0f}",
                "price_high": f"{high:,.0f}",
                "price_raw":  price,
            }
        except Exception as e:
            error = f"Prediction failed: {e}"

    return render_template("predict.html",
                           result=result, form_data=form_data, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    try:
        X = prepare_input(data, encoders, scaler)
        price = float(model.predict(X)[0])
        price = max(50_000, round(price / 1000) * 1000)
        mape_frac = metrics["mape"] / 100
        return jsonify({
            "estimated_price": price,
            "range_low":       round(price * (1 - mape_frac) / 1000) * 1000,
            "range_high":      round(price * (1 + mape_frac) / 1000) * 1000,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
