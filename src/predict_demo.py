"""Fair Price Lens: terminal demo. Predict a fair price and a likely range for one car.

Run from the project folder:  python src/predict_demo.py
Change the values in CAR below to try another car.
"""
from fair_price import check_deal, estimate, explain, load_model

# ---- Change these values to try a different car ----
CAR = {
    "make": "Toyota",
    "make_model": "Toyota Corolla",
    "year": 2018,
    "mileage_km": 62000,
    "engine_cc": 1300,
    "fuel": "Petrol",
    "transmission": "Manual",
    "body": "Sedan",
    "city": "Lahore",
    "color": "White",
    "is_imported": 0,
    "is_registered": 1,
}
ASKING_PRICE = 4_200_000  # a seller's asking price to check, in PKR (use None to skip)
# -----------------------------------------------------

VERDICTS = {
    "below": "BELOW the likely range: looks like a good deal",
    "inside": "INSIDE the likely range: a fair price",
    "above": "ABOVE the likely range: looks overpriced",
}


def main():
    bundle = load_model()
    result = estimate(bundle, CAR)
    print(f"Car: {CAR['year']} {CAR['make_model']}, {CAR['mileage_km']:,} km, {CAR['engine_cc']} cc, "
          f"{CAR['transmission']}, {CAR['city']}")
    print(f"Estimated fair price : PKR {result['price']:,.0f}")
    print(f"Likely range         : PKR {result['low']:,.0f}  to  PKR {result['high']:,.0f}")

    if ASKING_PRICE:
        deal = check_deal(ASKING_PRICE, result)
        print(f"Asking price         : PKR {ASKING_PRICE:,.0f} ({deal['diff_pct']:+.1f}% vs estimate)"
              f" -> {VERDICTS[deal['verdict']]}")

    base, factors = explain(bundle, CAR)
    print(f"\nWhat moved the price (starting from a typical PKR {base:,.0f}):")
    for row in factors.head(5).itertuples():
        print(f"  {row.factor:<18} {row.effect_pct:+.1f}%")


if __name__ == "__main__":
    main()
