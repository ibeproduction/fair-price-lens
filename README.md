# Fair Price Lens

**What is this used car really worth?** Fair Price Lens is a machine learning project that estimates the fair price of a used car in Pakistan. It learned from 68,011 real PakWheels ads, and it comes with a web app anyone can use.

![The Fair Price Lens app estimating the price of a Toyota Corolla](docs/images/app_estimate.png)

## The problem

Used car prices in Pakistan are set by negotiation, not data.

- **Buyers overpay.** Almost identical cars are listed at very different prices, so it is hard to tell a good deal from an inflated one.
- **Sellers misprice.** Too high and the car does not sell. Too low and they lose money.

## The solution

A regression model trained on real ads predicts a fair price from the car's make, model, year, mileage, engine and other details. A Streamlit app shows the price, a likely range, and the reasons behind it.

## Key features

- **Instant price estimate** for 125 car models from 28 brands
- **Likely price range** around every estimate
- **Deal checker** that says if an asking price is below, inside or above the range
- **"Why this price?" chart** that shows what raised or lowered the price of that car (SHAP values)
- **Market explorer** with price by age, mileage, brand and model
- **Model scoreboard** that compares every algorithm

## Results

Tested on 13,603 ads that were kept out of training:

| Model | R² | MAE (PKR) | RMSE (PKR) | MAPE |
|---|---|---|---|---|
| Linear Regression | 0.845 | 494,574 | 1,913,929 | 12.5% |
| Random Forest | **0.964** | 304,121 | **928,357** | 9.3% |
| XGBoost | 0.959 | 302,209 | 982,827 | **8.9%** |
| **XGBoost (tuned), final model** | 0.960 | **301,246** | 974,370 | **8.9%** |

The goal was an R² above 0.85, and the final model reaches **0.960**. Half of its estimates are within 6% of the asking price, and 90% are within 20%.

**Why XGBoost and not Random Forest?** They are very close. Random Forest is slightly ahead on R² and RMSE, which a few very expensive cars dominate. XGBoost has the lower average error (MAE and MAPE) and the better cross-validation score, so it is more accurate for a typical car.

| What drives the price | Predicted and actual prices |
|---|---|
| ![Feature importance](results/feature_importance.png) | ![Predicted vs actual](results/predicted_vs_actual.png) |

Scores can change slightly in the third decimal place with a different computer or library version.

## How to run it

You need [Python 3.11](https://www.python.org/downloads/).

**1. Get the project**

```bash
git clone https://github.com/ibeproduction/fair-price-lens.git
cd fair-price-lens
```

**2. Install the libraries**

Windows:

```powershell
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Mac or Linux:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**3. Start the app**

```bash
streamlit run app.py
```

It opens in your browser at http://localhost:8501. The trained model is included, so you do not need to train anything first.

### Other commands

| Command | What it does |
|---|---|
| `python src/predict_demo.py` | Prints an estimate for one car in the terminal |
| `python src/clean_data.py` | Rebuilds the cleaned dataset from the raw file |
| `python src/train_models.py` | Trains, compares and tunes the models (about 3 minutes) |
| `pip install -r requirements-dev.txt`, then `pytest` | Runs the tests |

Sample output of `predict_demo.py`:

```text
Car: 2018 Toyota Corolla, 62,000 km, 1300 cc, Manual, Lahore
Estimated fair price : PKR 4,236,566
Likely range         : PKR 3,644,438  to  PKR 4,516,611
Asking price         : PKR 4,200,000 (-0.9% vs estimate) -> INSIDE the likely range: a fair price
```

## How it works

1. **Collect:** 77,878 PakWheels ads from 2023.
2. **Clean:** remove missing values, duplicates and impossible values, which leaves 68,011 ads.
3. **Engineer:** add car age, km per year, and flags for imported and registered cars.
4. **Model:** compare three algorithms with 5-fold cross-validation, then tune XGBoost. The models learn log(price), so cheap and expensive cars are treated fairly.
5. **Deploy:** save the model and use it in the Streamlit app.

The reasons behind each choice are in [docs/DATASET_AND_ALGORITHMS.md](docs/DATASET_AND_ALGORITHMS.md), and the [notebook](notebooks/fair_price_lens.ipynb) walks through the whole project with charts.

## Project structure

```text
fair-price-lens/
├── app.py                     Streamlit app
├── src/
│   ├── clean_data.py          Raw ads to cleaned dataset
│   ├── train_models.py        Train, compare, tune and save the models
│   ├── fair_price.py          Prediction code shared by the app and the demo
│   └── predict_demo.py        Terminal demo
├── notebooks/                 Step-by-step notebook
├── data/                      Raw data, cleaned data and a 2,000-row sample
├── models/                    Trained model
├── results/                   Scores and charts
├── docs/                      Dataset and algorithm notes, articles, screenshots
├── tests/                     Automatic tests
└── viva/                      Viva guide (Word file)
```

## Dataset

The data is the Kaggle dataset *Pakistan Used Car Prices 2023*, which contains ads from [PakWheels](https://www.pakwheels.com). This copy came from [saddamkhan11/pakwheels-car-price-prediction](https://github.com/saddamkhan11/pakwheels-car-price-prediction).

| File | Rows | Use |
|---|---|---|
| `data/raw_pakwheels_2023.csv` | 77,878 | Original data |
| `data/fair_price_lens_cars.csv` | 68,011 | Cleaned data, used for training and by the app |
| `data/fair_price_lens_sample_2000.csv` | 2,000 | Small sample for a quick look |

## Limits

- The model learned from **asking prices**, not final sale prices.
- The ads are from **2023**, so the estimates are at 2023 price levels.
- The data does not say anything about the car's **condition**, such as accidents or repainting.
- The likely range should hold 80% of real prices, but on the test ads it held **74%**. It is a little too narrow.
- A few test ads (387 of 13,603) match a training ad on everything except price, probably because the car was advertised twice. Without them, R² is 0.958.

## Future improvements

- Retrain on newer ads
- Add the car's condition, taken from the ad descriptions
- Widen the likely range so it really holds 80% of prices
- Put the app online so anyone can try it in a browser

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Plotly, Streamlit, Jupyter and pytest.

## Links

- Medium article: [read it here](docs/articles/medium-article.md) (Medium link coming soon)
- DEV.to article: [read it here](docs/articles/devto-article.md) (DEV.to link coming soon)
- YouTube demo (in Urdu): [watch the video](https://youtu.be/ZwZLCg5Vl3k)

## Author and license

Made by **Ibrahim Asim** for the Machine Learning Project Challenge.

The code is under the [MIT License](LICENSE). The license does not cover the data, which belongs to its original owners.
