# How I built a used car price predictor with XGBoost and Streamlit

![Fair Price Lens: what is this used car really worth?](cover-image.png)

*This article was written with the help of an AI writing assistant. The code, data and results are in the public repository linked below.*

Fair Price Lens estimates the fair price of a used car in Pakistan. You enter the car's details, and it gives you a price, a likely range and the reasons behind the number. This post walks through the code, from a raw CSV file to a tested Streamlit app.

The full project is on GitHub: [ibeproduction/fair-price-lens](https://github.com/ibeproduction/fair-price-lens)

![The app estimating the price of a 2015 Toyota Corolla](../../docs/images/app_estimate.png)

## The problem and the plan

Used car prices in Pakistan are mostly set by negotiation. In my data, the middle 90% of asking prices for a 2015 Toyota Corolla, 1300 cc and manual, runs from PKR 27.5 lakh to 37.5 lakh (one lakh is 100,000). A buyer looking at one ad can't easily tell which end of that range it belongs to.

Price is a number, so this is a regression problem. The plan has five steps:

1. Clean the raw ads
2. Add useful features
3. Compare three algorithms and tune one
4. Add a price range and an explanation
5. Put it all in a web app

**Tools:** Python 3.11, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Plotly, Streamlit and pytest.

## Step 1: Clean the data

The dataset is *Pakistan Used Car Prices 2023* from Kaggle, which contains 77,878 ads from PakWheels. I used a copy from [this GitHub repository](https://github.com/saddamkhan11/pakwheels-car-price-prediction).

Some values can't be guessed, such as a missing price, so those rows go. Others have a sensible label. A blank `assembly` means the car was assembled locally.

```python
import pandas as pd

df = pd.read_csv("data/raw_pakwheels_2023.csv")

df = df.dropna(subset=["price", "year", "engine", "fuel"])
df = df.drop_duplicates(subset=[c for c in df.columns if c != "addref"])
df["assembly"] = df["assembly"].fillna("Local")
```

The duplicate check ignores `addref`, the ad number. The same car posted twice gets two different numbers, so checking every column would miss it.

Next come the impossible values. In the raw file, 2,605 ads have a mileage under 100 km, and 68 say exactly 999,999 km. These are probably typed just to get past a required field.

```python
df = df[df["price"].between(200_000, 100_000_000)]
df = df[df["mileage"].between(100, 500_000)]
df = df[df["engine"].between(600, 6_000)]
df = df[df["year"] >= 1990]
```

I also kept only the car models with at least 30 ads, so the algorithm has enough examples of each one.

| Step | Ads left |
|---|---|
| Raw file | 77,878 |
| Remove missing values | 71,955 |
| Remove duplicates | 71,617 |
| Remove impossible values | 69,888 |
| Keep models with 30 or more ads | **68,011** |

That leaves 125 car models from 28 brands.

## Step 2: Add features

A model can learn more easily from "8 years old" than from "2015". Mileage also means more when you know the car's age.

```python
df["car_age"] = 2023 - df["year"]
df["km_per_year"] = (df["mileage"] / df["car_age"].clip(lower=1)).round(0)
df["is_imported"] = (df["assembly"] == "Imported").astype(int)
```

The `.clip(lower=1)` avoids dividing by zero for cars from 2023.

The repository saves the cleaned file, so the next steps start from there:

```python
import numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/fair_price_lens_cars.csv")

NUM = ["car_age", "mileage_km", "km_per_year", "engine_cc", "is_imported", "is_registered"]
CAT = ["make", "make_model", "fuel", "transmission", "body", "city", "color"]

X, y = df[NUM + CAT], np.log1p(df["price_pkr"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

The target is the logarithm of the price. Prices in the data go from PKR 2 lakh to PKR 10 crore (100 million). Without the log, a few luxury cars would dominate the training. With it, being 10% wrong on a Suzuki Mehran counts about the same as being 10% wrong on a Land Cruiser.

## Step 3: Compare the models

Putting the encoder and the model in one scikit-learn `Pipeline` means the encoding is learned from the training data only. It also means one saved file holds everything needed for a prediction.

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

def tree_prep():
    return ColumnTransformer([
        ("num", "passthrough", NUM),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
    ])

params = dict(n_estimators=800, learning_rate=0.05, max_depth=8, min_child_weight=1,
              subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42)

model = Pipeline([("prep", tree_prep()), ("model", XGBRegressor(**params))])
model.fit(X_train, y_train)
```

Those parameters came from `RandomizedSearchCV`, which tried 15 combinations with 3-fold cross-validation. Random Forest uses the same encoder. Linear Regression gets one-hot columns and scaled numbers, because it would read ordinal codes as real quantities.

To score the models in rupees, I converted the predictions back with `np.expm1`. These are the results on 13,603 ads the models never saw:

| Model | R² | MAE (PKR) | RMSE (PKR) | MAPE |
|---|---|---|---|---|
| Linear Regression | 0.845 | 494,574 | 1,913,929 | 12.5% |
| Random Forest | **0.964** | 304,121 | **928,357** | 9.3% |
| XGBoost | 0.959 | 302,209 | 982,827 | **8.9%** |
| XGBoost (tuned) | 0.960 | **301,246** | 974,370 | **8.9%** |

My target was an R² above 0.85. Linear Regression just misses it, and the tree models pass it easily.

I chose the tuned XGBoost even though Random Forest has a slightly higher R². R² and RMSE punish large errors heavily, so a few very expensive cars decide them. The average error (MAE and MAPE) says more about a typical car, and XGBoost is better there. It also did better in cross-validation.

Half of its estimates are within 6% of the asking price, and 90% are within 20%.

![Predicted prices plotted against actual prices](../../results/predicted_vs_actual.png)

## Step 4: Add a price range

One number looks more certain than it is, so the app also shows a likely range. XGBoost can predict a percentile when you change its objective. One extra model learns the 10th percentile and another learns the 90th.

```python
bands = {}
for q in (0.1, 0.9):
    bands[q] = Pipeline([("prep", tree_prep()), ("model", XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=q, **params))])
    bands[q].fit(X_train, y_train)

low, high = bands[0.1].predict(X_test), bands[0.9].predict(X_test)
coverage = ((y_test >= low) & (y_test <= high)).mean()
print(f"{coverage:.0%}")  # 74%
```

This range should hold 80% of real prices, but on the test data it held 74%. It is a little too narrow. I would not have known without measuring it, so check the coverage if you build one of these.

## Step 5: Explain each price

The app has a "Why this price?" chart based on SHAP values, which split a prediction into the effect of each feature. XGBoost can calculate them itself, so I did not need another library:

```python
import xgboost as xgb

car = X_test.iloc[[0]]
prep, booster = model.named_steps["prep"], model.named_steps["model"].get_booster()
shap_values = booster.predict(xgb.DMatrix(prep.transform(car)), pred_contribs=True)[0]

effect_pct = np.expm1(shap_values[:-1]) * 100  # the last value is the starting point
for name, effect in zip(NUM + CAT, effect_pct):
    print(f"{name:<15} {effect:+.1f}%")
```

The model predicts the log of the price, so its SHAP values are in log units too. `np.expm1` turns them into percentages. The effects multiply together, so you can't add the percentages up, and the app says so under the chart.

In the Corolla screenshot above, the automatic transmission raises the price by 19.2%, while the 1300 cc engine lowers it by 5.3%.

## Step 6: Build the app

The prediction code lives in `src/fair_price.py`, and the app, the terminal demo and the tests all import it. That way, the app can't calculate a feature differently from the demo.

A cut-down version of the app looks like this:

```python
import sys
import streamlit as st

sys.path.insert(0, "src")
from fair_price import estimate, load_model

@st.cache_resource
def get_model():
    return load_model()

mileage = st.number_input("Mileage (km)", 100, 500_000, 62_000, step=1_000)
car = {
    "make": "Toyota", "make_model": "Toyota Corolla", "year": 2018, "mileage_km": int(mileage),
    "engine_cc": 1300, "fuel": "Petrol", "transmission": "Manual", "body": "Sedan",
    "city": "Lahore", "color": "White", "is_imported": 0, "is_registered": 1,
}
result = estimate(get_model(), car)
st.metric("Estimated fair price", f"PKR {result['price']:,.0f}")
```

Streamlit runs the whole script again each time you change an input. `@st.cache_resource` keeps the model in memory, so it loads only once.

The full app also has a deal checker for an asking price, a market explorer and a page of model scores.

![The market explorer, with prices by age, mileage and brand](../../docs/images/app_market.png)

## Step 7: Test it

The most useful test checks that a car typed into the app turns into exactly the same features the model was trained on:

```python
def test_features_match_training_data(bundle, data):
    for _, row in data.sample(50, random_state=0).iterrows():
        built = build_features(row.drop(["car_age", "km_per_year"]).to_dict(), bundle["features"]).iloc[0]
        for feature in bundle["features"]:
            assert built[feature] == row[feature], feature
```

If the two ever differ, the app still shows a price, but it will be wrong and nothing will crash. Streamlit also has a testing tool called `AppTest`, which runs the app without a browser. One of my tests uses it to select every brand and check for errors.

## Challenges

**Library versions.** The first saved model came from a newer scikit-learn than the one that runs on Python 3.11. I retrained it with matching versions and pinned them in `requirements.txt`. If you share a `.joblib` file, pin the versions that made it.

**Repeated ads.** Cleaning removes exact duplicates, but 387 test ads still match a training ad on everything except the price. The same car was probably advertised twice. That could make the score look better than it is, so I removed those ads and scored again. R² went from 0.960 to 0.958, so the result holds.

## Limits

- The model learned asking prices, and the final sale price is often different.
- The ads are from 2023, so the estimates are at 2023 price levels.
- The data says nothing about accidents, repainting or general condition.

## Run it yourself

You need Python 3.11. The trained model is included.

```bash
git clone https://github.com/ibeproduction/fair-price-lens.git
cd fair-price-lens
python -m venv venv
venv\Scripts\activate        # Mac or Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## What I learned

- Cleaning decisions matter. A mileage of 999,999 km looks like a normal number to an algorithm.
- Always include a simple baseline. Linear Regression showed how much the tree models really add.
- Look at more than one metric. R² alone would have picked a different model.

Next, I want to retrain it on newer ads and widen the price range until it really holds 80% of prices.

The code, data and notebook are all here: [github.com/ibeproduction/fair-price-lens](https://github.com/ibeproduction/fair-price-lens). If you have an idea for improving the price range, tell me in the comments.
