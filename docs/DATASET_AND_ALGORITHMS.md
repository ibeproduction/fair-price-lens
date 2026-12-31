# Fair Price Lens: dataset and algorithms

Ibrahim Asim · Machine Learning Project Challenge

## 1. Dataset

**Source.** Real used car ads from PakWheels.com (Pakistan's largest car classifieds site), from the public Kaggle dataset *Pakistan Used Car Prices 2023*. The copy used here was taken from the public GitHub repository [saddamkhan11/pakwheels-car-price-prediction](https://github.com/saddamkhan11/pakwheels-car-price-prediction), which redistributes it.

**Size.** 77,878 raw ads, **68,011 rows after cleaning** (far above the 1,500-row minimum). A random 2,000-row sample is also included for quick demos.

| File | Rows | Use |
|---|---|---|
| `data/raw_pakwheels_2023.csv` | 77,878 | Original data, never edited |
| `data/fair_price_lens_cars.csv` | 68,011 | Cleaned data used to train the model |
| `data/fair_price_lens_sample_2000.csv` | 2,000 | Small sample for a quick look |

**Columns in the cleaned dataset**

| Column | Meaning |
|---|---|
| `ad_id` | PakWheels ad number |
| `make`, `model`, `make_model` | Brand, model, and both together (e.g. Toyota Corolla) |
| `year`, `car_age` | Model year, and age in years (2023 minus year) |
| `mileage_km`, `km_per_year` | Odometer reading, and average km driven per year |
| `engine_cc` | Engine size in cc |
| `fuel` | Petrol, Diesel or Hybrid |
| `transmission` | Manual or Automatic |
| `body` | Sedan, Hatchback, SUV and so on |
| `assembly`, `is_imported` | Local or Imported, and a 0/1 flag |
| `color` | Paint colour (top 12, rest grouped as Other) |
| `city` | City where the car is listed (top 20, rest grouped as Other) |
| `registered`, `is_registered` | Registration city, and a 0/1 flag for registered |
| `price_pkr` | Asking price in PKR (the target) |

**Cleaning steps** (`src/clean_data.py`, counts in `results/cleaning_log.csv`)

| Step | Rows left |
|---|---|
| Raw listings | 77,878 |
| Drop rows missing price, year, engine or fuel | 71,955 |
| Drop duplicate ads | 71,617 |
| Remove outliers: price outside PKR 2 lakh to 10 crore, mileage under 100 km or over 500,000 km (placeholders like 1 and 999,999), engine outside 600 to 6,000 cc, year before 1990 | 69,888 |
| Keep car models with at least 30 ads, so each model has enough examples to learn from | 68,011 |

Blank `assembly` was filled as Local, blank `body` and `color` as Unknown, and rare cities and colours were grouped as Other.

## 2. Algorithms used and why

The target is a number (price), so this is a **regression** problem. Prices are skewed (a few very expensive cars), so every model predicts **log(price)** and the result is converted back to PKR. This stops the expensive cars from dominating training and makes errors roughly proportional to the car's price.

Data split: 80% training (54,408 rows), 20% held-out test (13,603 rows). Model choice used 5-fold cross-validation on the training set only.

| Algorithm | Why it is in the project |
|---|---|
| **Linear Regression** | The baseline. It is simple, fast and easy to explain: each feature adds or removes a fixed percentage of price. If a complex model cannot beat it, the complexity is not worth it. Its weakness is that it cannot capture interactions, such as mileage mattering more for an old car than a new one. |
| **Random Forest** | Averages hundreds of decision trees built on random parts of the data. It captures non-linear effects and interactions automatically, needs no scaling and is hard to overfit. It is a strong, reliable tabular model. |
| **XGBoost (gradient boosting)** | Builds trees one after another, each fixing the errors of the previous ones. It is usually the most accurate method for tabular data like car listings, trains faster than Random Forest here, and has regularisation to control overfitting. **Chosen as the final model.** |
| **XGBoost quantile regression** | Two extra XGBoost models predict the 10th and 90th percentile price. Together they give the "likely range" shown in the app. |
| **Permutation importance** | Shuffles one feature at a time on the test set and measures how much accuracy drops. This gives the "what drives the price" chart. For a single car, the app uses SHAP values from XGBoost to show what raised or lowered its price. |

**Encoding.** Linear Regression gets one-hot encoded categories and scaled numbers. Tree models get ordinal codes, because trees split on thresholds and do not need one-hot columns.

**Tuning.** The best model (XGBoost) was tuned with `RandomizedSearchCV` (15 combinations, 3-fold CV) over number of trees, learning rate, depth, minimum child weight, row sampling and column sampling. Best: 800 trees, learning rate 0.05, max depth 8, subsample 0.8, colsample 0.8, min child weight 1.

## 3. Results on unseen test data

| Model | CV R² (log) | Test R² (PKR) | MAE (PKR) | RMSE (PKR) | MAPE |
|---|---|---|---|---|---|
| Linear Regression | 0.952 | 0.845 | 494,574 | 1,913,929 | 12.5% |
| Random Forest | 0.968 | **0.964** | 304,121 | **928,357** | 9.3% |
| XGBoost | 0.972 | 0.959 | 302,209 | 982,827 | 8.9% |
| **XGBoost (tuned)** | 0.972 | 0.960 | **301,246** | 974,370 | 8.9% |

The proposal target was R² above 0.85. The tuned XGBoost reaches **0.960**, and its predictions are about 9% away from the asking price on average. Random Forest is slightly ahead on R² and RMSE, which a few very expensive cars dominate. XGBoost has the lower average error (MAE and MAPE) and the better cross-validation score, so it is the final model. Linear Regression falls just short of the target (0.845), which shows why the tree models were needed.

**Price range.** The 10th to 90th percentile band should contain the real price about 80% of the time. On the test set it contains it **74%** of the time, so the range is slightly too narrow. The median band width is about PKR 551,000.

**What drives the price** (drop in R² when the feature is shuffled)

| Feature | Importance |
|---|---|
| Car age | 0.453 |
| Engine cc | 0.385 |
| Make and model | 0.097 |
| Transmission | 0.072 |
| Mileage | 0.042 |
| Make | 0.021 |
| Km per year | 0.019 |
| Body type | 0.009 |

Age and engine size dominate. Mileage matters less than expected because it is strongly tied to age, so age already carries most of its information.

Charts: `results/model_comparison.png`, `results/feature_importance.png`, `results/predicted_vs_actual.png`.

## 4. Limits

- Prices are **asking prices**, not final sale prices, so the model learns what sellers ask.
- The data is from 2023. Pakistani car prices have risen since, so the app states the data year, and the model should be retrained on fresh listings.
- The car's condition (e.g. original paint, accident history) is not in this dataset. It is only in the ad descriptions, so adding it would need scraping and text processing.

## 5. How to run

```bash
pip install -r requirements.txt
python src/clean_data.py      # builds the cleaned dataset (~5 seconds)
python src/train_models.py    # trains, compares, tunes, saves charts and model (~2.5 minutes)
```

The saved model `models/fair_price_lens_model.joblib` holds the tuned price model, the low and high range models and the feature list, which `app.py` loads.
