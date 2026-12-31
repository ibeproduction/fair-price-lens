"""Tests for the prediction code. Run with:  pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fair_price import (  # noqa: E402
    DATA_PATH,
    FACTORS,
    build_features,
    check_deal,
    estimate,
    explain,
    load_model,
)

CAR = {
    "make": "Toyota", "make_model": "Toyota Corolla", "year": 2018, "mileage_km": 62000, "engine_cc": 1300,
    "fuel": "Petrol", "transmission": "Manual", "body": "Sedan", "city": "Lahore", "color": "White",
    "is_imported": 0, "is_registered": 1,
}


@pytest.fixture(scope="module")
def bundle():
    return load_model()


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(DATA_PATH)


def test_cleaned_data_is_valid(data):
    assert len(data) >= 1500
    assert data.notna().all().all()
    assert data["ad_id"].is_unique
    assert data["price_pkr"].between(200_000, 100_000_000).all()
    assert data["mileage_km"].between(100, 500_000).all()
    assert (data["car_age"] == 2023 - data["year"]).all()


def test_features_match_training_data(bundle, data):
    """A car typed into the app must become the same features the model was trained on."""
    for _, row in data.sample(50, random_state=0).iterrows():
        built = build_features(row.drop(["car_age", "km_per_year"]).to_dict(), bundle["features"]).iloc[0]
        for feature in bundle["features"]:
            assert built[feature] == row[feature], feature


def test_estimate_is_sensible(bundle):
    result = estimate(bundle, CAR)
    assert result["low"] <= result["price"] <= result["high"]
    assert 3_000_000 < result["price"] < 6_000_000


def test_newer_car_costs_more(bundle):
    assert estimate(bundle, {**CAR, "year": 2021})["price"] > estimate(bundle, {**CAR, "year": 2010})["price"]


def test_accuracy_on_sample(bundle, data):
    sample = data.sample(2000, random_state=1)
    predicted = np.expm1(bundle["model"].predict(sample[bundle["features"]]))
    assert (np.abs(predicted - sample["price_pkr"]) / sample["price_pkr"]).mean() < 0.12


def test_explanation_adds_up_to_the_estimate(bundle):
    base, factors = explain(bundle, CAR)
    rebuilt = np.expm1(np.log1p(base) + factors["log_effect"].sum())
    assert rebuilt == pytest.approx(estimate(bundle, CAR)["price"], rel=1e-3)


def test_every_feature_belongs_to_one_factor(bundle):
    assert sorted(c for cols in FACTORS.values() for c in cols) == sorted(bundle["features"])


def test_check_deal():
    result = {"price": 100, "low": 90, "high": 115}
    assert check_deal(80, result)["verdict"] == "below"
    assert check_deal(100, result)["verdict"] == "inside"
    assert check_deal(120, result) == {"verdict": "above", "diff_pct": pytest.approx(20)}


@pytest.mark.parametrize("bad", [{**CAR, "year": 2030}, {k: v for k, v in CAR.items() if k != "city"}])
def test_bad_input_is_rejected(bundle, bad):
    with pytest.raises(ValueError):
        build_features(bad, bundle["features"])
