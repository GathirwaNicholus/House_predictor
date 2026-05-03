"""
generate_data.py
Generates a synthetic housing dataset (~3,000 rows) with realistic
price distributions based on US suburban housing market patterns.
Run once: python generate_data.py
"""

import numpy as np
import pandas as pd
import os

np.random.seed(99)
N = 3000


def generate_dataset(n=N):
    # Location tiers (think neighbourhoods of varying prestige)
    location_tier = np.random.choice(
        ["Premium", "Established", "Developing", "Entry-level"],
        n, p=[0.15, 0.35, 0.30, 0.20]
    )
    location_mult = {
        "Premium": 1.55, "Established": 1.15,
        "Developing": 0.90, "Entry-level": 0.72
    }

    bedrooms = np.random.choice([1, 2, 3, 4, 5, 6], n,
                                 p=[0.04, 0.18, 0.38, 0.27, 0.10, 0.03])
    bathrooms = np.clip(
        np.round(bedrooms * np.random.uniform(0.5, 0.9, n) +
                 np.random.normal(0, 0.3, n), 1),
        1, bedrooms + 1
    )
    bathrooms = (bathrooms * 2).round() / 2  # nearest 0.5

    sqft_living = np.clip(
        bedrooms * 350 + np.random.normal(0, 250, n) +
        np.where(location_tier == "Premium", 400, 0),
        500, 6500
    ).round(-1).astype(int)

    sqft_lot = np.clip(
        sqft_living * np.random.uniform(1.5, 5.0, n) +
        np.random.normal(0, 500, n),
        1000, 40000
    ).round(-2).astype(int)

    year_built = np.random.choice(range(1950, 2024), n)
    condition = np.random.choice(
        ["Excellent", "Good", "Fair", "Poor"],
        n, p=[0.20, 0.50, 0.22, 0.08]
    )
    condition_mult = {"Excellent": 1.12, "Good": 1.0, "Fair": 0.88, "Poor": 0.74}

    garage = np.random.choice([0, 1, 2, 3], n, p=[0.10, 0.30, 0.48, 0.12])
    pool    = np.random.choice([0, 1], n, p=[0.82, 0.18])
    stories = np.random.choice([1, 2, 3], n, p=[0.45, 0.48, 0.07])

    # Price model
    base_price = (
        85_000
        + sqft_living * 95
        + sqft_lot * 1.8
        + bedrooms * 8_000
        + bathrooms * 12_000
        + garage * 14_000
        + pool * 22_000
        + stories * 6_000
        + (2024 - year_built) * -180     # depreciation
    )

    loc_mult_arr = np.array([location_mult[l] for l in location_tier])
    cond_mult_arr = np.array([condition_mult[c] for c in condition])

    price = (base_price * loc_mult_arr * cond_mult_arr *
             np.random.normal(1.0, 0.06, n))
    price = np.clip(price, 50_000, 2_500_000).round(-3).astype(int)

    df = pd.DataFrame({
        "bedrooms":      bedrooms,
        "bathrooms":     bathrooms,
        "sqft_living":   sqft_living,
        "sqft_lot":      sqft_lot,
        "floors":        stories,
        "condition":     condition,
        "garage_spaces": garage,
        "has_pool":      pool,
        "year_built":    year_built,
        "location_tier": location_tier,
        "price":         price,
    })
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    out = "data/housing.csv"
    df.to_csv(out, index=False)
    print(f"Dataset saved → {out}  ({len(df)} rows)")
    print(f"Price range: ${df['price'].min():,} – ${df['price'].max():,}")
    print(f"Median price: ${df['price'].median():,.0f}")
