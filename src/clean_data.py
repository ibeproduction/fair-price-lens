"""Fair Price Lens: clean raw PakWheels listings into a model-ready dataset.

Input : data/raw_pakwheels_2023.csv  (PakWheels listings, Kaggle "Pakistan Used Car Prices 2023")
Output: data/fair_price_lens_cars.csv        full cleaned dataset
        data/fair_price_lens_sample_2000.csv  2,000-row random sample for quick demos
        results/cleaning_log.csv              rows kept after each cleaning step
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_pakwheels_2023.csv"
REFERENCE_YEAR = 2023  # year the listings were scraped; used to compute car age

log = []


def step(df, name):
    log.append({"step": name, "rows": len(df)})
    return df


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    df = pd.read_csv(RAW)
    df = step(df, "raw listings")

    # 1. Missing values in fields we cannot guess
    df = df.dropna(subset=["price", "year", "engine", "fuel"])
    df = step(df, "drop rows missing price, year, engine or fuel")

    # 2. Duplicates: same ad posted twice (all columns except the ad id identical)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "addref"])
    df = step(df, "drop duplicate ads")

    # 3. Fill categorical gaps with explicit labels
    df["assembly"] = df["assembly"].fillna("Local")  # blank in source means locally assembled
    df["body"] = df["body"].fillna("Unknown")
    df["color"] = df["color"].fillna("Unknown")

    # 4. Standardise units and types
    df["year"] = df["year"].astype(int)
    df["engine"] = df["engine"].astype(int)
    df["mileage"] = df["mileage"].astype(int)
    df["price"] = df["price"].astype(int)
    for c in ["city", "make", "model", "body", "color", "registered", "transmission", "fuel"]:
        df[c] = df[c].astype(str).str.strip()

    # 5. Outliers and impossible values
    df = df[(df["price"] >= 200_000) & (df["price"] <= 100_000_000)]  # PKR 2 lakh to 10 crore
    df = df[(df["mileage"] >= 100) & (df["mileage"] <= 500_000)]  # drops 1 km and 999,999 km placeholders
    df = df[(df["engine"] >= 600) & (df["engine"] <= 6_000)]  # 600 cc to 6.0 L
    df = df[df["year"] >= 1990]
    df = step(df, "remove outliers (price, mileage, engine, year)")

    # 6. Feature engineering
    df["car_age"] = REFERENCE_YEAR - df["year"]
    df["km_per_year"] = (df["mileage"] / df["car_age"].clip(lower=1)).round(0).astype(int)
    df["is_registered"] = (df["registered"] != "Un-Registered").astype(int)
    df["is_imported"] = (df["assembly"] == "Imported").astype(int)
    df["make_model"] = df["make"] + " " + df["model"]

    # Group rare categories so the model does not memorise one-off values
    top_models = df["make_model"].value_counts()
    df = df[df["make_model"].isin(top_models[top_models >= 30].index)]  # need 30+ ads to learn a model's price
    df = step(df, "keep car models with at least 30 ads")
    top_cities = df["city"].value_counts().head(20).index
    df["city"] = df["city"].where(df["city"].isin(top_cities), "Other")
    top_colors = df["color"].value_counts().head(12).index
    df["color"] = df["color"].where(df["color"].isin(top_colors), "Other")

    cols = [
        "addref", "make", "model", "make_model", "year", "car_age", "mileage", "km_per_year",
        "engine", "fuel", "transmission", "body", "assembly", "is_imported", "color",
        "city", "registered", "is_registered", "price",
    ]
    df = df[cols].rename(columns={
        "addref": "ad_id", "engine": "engine_cc", "mileage": "mileage_km", "price": "price_pkr",
    })
    df = df.reset_index(drop=True)

    df.to_csv(ROOT / "data" / "fair_price_lens_cars.csv", index=False)
    df.sample(2000, random_state=42).to_csv(ROOT / "data" / "fair_price_lens_sample_2000.csv", index=False)
    pd.DataFrame(log).to_csv(ROOT / "results" / "cleaning_log.csv", index=False)
    print(pd.DataFrame(log).to_string(index=False))
    print("final shape:", df.shape)


if __name__ == "__main__":
    main()
