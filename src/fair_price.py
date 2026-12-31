"""Fair Price Lens: shared prediction code used by the app, the demo script and the tests."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fair_price_lens_model.joblib"
DATA_PATH = ROOT / "data" / "fair_price_lens_cars.csv"
REFERENCE_YEAR = 2023  # the ads were collected in 2023, so car age is counted from then

# Model features that describe the same thing are shown as one factor.
FACTORS = {
    "Make and model": ["make", "make_model"],
    "Age": ["car_age"],
    "Mileage": ["mileage_km", "km_per_year"],
    "Engine size": ["engine_cc"],
    "Transmission": ["transmission"],
    "Fuel": ["fuel"],
    "Body type": ["body"],
    "City": ["city"],
    "Colour": ["color"],
    "Local or imported": ["is_imported"],
    "Registration": ["is_registered"],
}


def load_model(path=MODEL_PATH):
    """Load the price model, the low and high range models, and the feature list."""
    return joblib.load(path)


def build_features(car, features):
    """Turn one car (a dict that includes `year`) into the one-row table the model expects."""
    row = dict(car)
    row["car_age"] = REFERENCE_YEAR - row.pop("year")
    if row["car_age"] < 0:
        raise ValueError(f"year must be {REFERENCE_YEAR} or earlier, because the data is from {REFERENCE_YEAR}")
    row["km_per_year"] = round(row["mileage_km"] / max(row["car_age"], 1))
    missing = [f for f in features if f not in row]
    if missing:
        raise ValueError(f"missing car details: {', '.join(missing)}")
    return pd.DataFrame([row])[features]


def estimate(bundle, car):
    """Return the estimated price and the likely low-to-high range, in PKR."""
    X = build_features(car, bundle["features"])
    price, low, high = (float(np.expm1(bundle[k].predict(X))[0]) for k in ("model", "low", "high"))
    return {"price": price, "low": min(low, price), "high": max(high, price)}


def check_deal(asking_price, result):
    """Compare an asking price with the likely range."""
    if asking_price < result["low"]:
        verdict = "below"
    elif asking_price > result["high"]:
        verdict = "above"
    else:
        verdict = "inside"
    return {"verdict": verdict, "diff_pct": (asking_price - result["price"]) / result["price"] * 100}


def explain(bundle, car):
    """Show how much each factor moves this car's price, using SHAP values.

    XGBoost calculates exact SHAP values itself (`pred_contribs`). The model predicts log(price),
    so each value is converted to a percentage: +10 means the factor multiplies the price by 1.10.
    Returns the typical price the model starts from, and a table sorted by size of effect.
    """
    X = build_features(car, bundle["features"])
    prep, model = bundle["model"].named_steps["prep"], bundle["model"].named_steps["model"]
    contribs = model.get_booster().predict(xgb.DMatrix(prep.transform(X)), pred_contribs=True)[0]
    # The preprocessor keeps the features in the same order as bundle["features"]; the last value is the base.
    by_feature = dict(zip(bundle["features"], contribs[:-1]))
    table = pd.DataFrame(
        [(name, float(sum(by_feature[c] for c in cols))) for name, cols in FACTORS.items()],
        columns=["factor", "log_effect"],
    )
    table["effect_pct"] = np.expm1(table["log_effect"]) * 100
    table = table.sort_values("log_effect", key=abs, ascending=False).reset_index(drop=True)
    return float(np.expm1(contribs[-1])), table
