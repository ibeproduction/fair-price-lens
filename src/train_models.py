"""Fair Price Lens: train, compare and tune price models.

Algorithms compared (as promised in the proposal):
  1. Linear Regression  - simple, interpretable baseline
  2. Random Forest      - non-linear bagged trees
  3. XGBoost            - gradient-boosted trees, usually best on tabular data
The best model is tuned with RandomizedSearchCV, and two quantile XGBoost
models give the low-to-high price range shown in the app.

Outputs go to results/ and models/.
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
RES, MOD = ROOT / "results", ROOT / "models"
SEED = 42

NUM = ["car_age", "mileage_km", "km_per_year", "engine_cc", "is_imported", "is_registered"]
CAT = ["make", "make_model", "fuel", "transmission", "body", "city", "color"]
FEATURES = NUM + CAT


def linear_prep():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])


def tree_prep():
    # Trees split on thresholds, so ordinal codes work and keep the matrix small.
    return ColumnTransformer([
        ("num", "passthrough", NUM),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
    ])


def metrics(y_true_log, y_pred_log):
    yt, yp = np.expm1(y_true_log), np.expm1(y_pred_log)
    return {
        "MAE_PKR": mean_absolute_error(yt, yp),
        "RMSE_PKR": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2": r2_score(yt, yp),
        "R2_log": r2_score(y_true_log, y_pred_log),
        "MAPE_%": float(np.mean(np.abs(yt - yp) / yt) * 100),
    }


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RES / name, dpi=150)
    plt.close(fig)


def main():
    RES.mkdir(exist_ok=True)
    MOD.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "fair_price_lens_cars.csv")
    X, y = df[FEATURES], np.log1p(df["price_pkr"])  # log price: prices are right-skewed
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"train {len(X_tr)}  test {len(X_te)}")

    models = {
        "Linear Regression": Pipeline([("prep", linear_prep()), ("model", LinearRegression())]),
        "Random Forest": Pipeline([("prep", tree_prep()), ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED))]),
        "XGBoost": Pipeline([("prep", tree_prep()), ("model", XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.8,
            colsample_bytree=0.8, n_jobs=-1, random_state=SEED))]),
    }

    cv = KFold(5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, pipe in models.items():
        t = time.time()
        cv_r2 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="r2", n_jobs=1)
        pipe.fit(X_tr, y_tr)
        m = metrics(y_te, pipe.predict(X_te))
        rows.append({"model": name, "CV_R2_log_mean": cv_r2.mean(), "CV_R2_log_std": cv_r2.std(), **m,
                     "train_seconds": round(time.time() - t, 1)})
        fitted[name] = pipe
        print(rows[-1])

    # Tune the best of the three
    search = RandomizedSearchCV(
        models["XGBoost"],
        {
            "model__n_estimators": [400, 800, 1200],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [6, 8, 10],
            "model__min_child_weight": [1, 3, 5],
            "model__subsample": [0.7, 0.8, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
        },
        n_iter=15, cv=KFold(3, shuffle=True, random_state=SEED), scoring="r2",
        random_state=SEED, n_jobs=1,
    )
    search.fit(X_tr, y_tr)
    best = search.best_estimator_
    m = metrics(y_te, best.predict(X_te))
    rows.append({"model": "XGBoost (tuned)", "CV_R2_log_mean": search.best_score_, "CV_R2_log_std": np.nan, **m,
                 "train_seconds": np.nan})
    print("best params", search.best_params_, m)

    board = pd.DataFrame(rows)
    board.to_csv(RES / "model_comparison.csv", index=False)
    print(board.round(3).to_string(index=False))

    # Price range: 10th and 90th percentile quantile models (an 80% band)
    qparams = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    bands = {}
    for a in (0.1, 0.9):
        q = Pipeline([("prep", tree_prep()), ("model", XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=a, n_jobs=-1, random_state=SEED, **qparams))])
        q.fit(X_tr, y_tr)
        bands[a] = q
    lo, hi = bands[0.1].predict(X_te), bands[0.9].predict(X_te)
    coverage = float(np.mean((y_te >= lo) & (y_te <= hi)))
    width = float(np.median(np.expm1(hi) - np.expm1(lo)))
    print(f"80% band coverage on test: {coverage:.3f}, median width PKR {width:,.0f}")

    # What drives price: permutation importance on held-out data
    pi = permutation_importance(best, X_te, y_te, n_repeats=5, random_state=SEED, scoring="r2", n_jobs=1)
    imp = pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean, "std": pi.importances_std}) \
        .sort_values("importance", ascending=False)
    imp.to_csv(RES / "feature_importance.csv", index=False)

    # Charts
    fig, ax = plt.subplots(figsize=(7, 4))
    b = board.set_index("model")["R2"]
    ax.barh(b.index, b.values, color=["#9aa5b1", "#7b8794", "#3e7cb1", "#1f4e79"])
    ax.axvline(0.85, ls="--", c="#c0392b", label="Target R² 0.85")
    ax.set_xlim(0, 1)
    ax.set_xlabel("R² on unseen test data (PKR)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=8)
    ax.set_title("Model comparison")
    for i, v in enumerate(b.values):
        ax.text(v - 0.02, i, f"{v:.3f}", va="center", ha="right", color="white", fontsize=9)
    save(fig, "model_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp["feature"][::-1], imp["importance"][::-1], color="#3e7cb1")
    ax.set_xlabel("Drop in R² when feature is shuffled")
    ax.set_title("What drives the price")
    save(fig, "feature_importance.png")

    pred, actual = np.expm1(best.predict(X_te)), np.expm1(y_te)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(actual / 1e6, pred / 1e6, s=3, alpha=0.3)
    lim = [0.2, 100]
    ax.plot(lim, lim, c="#c0392b")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual price (PKR million)")
    ax.set_ylabel("Predicted price (PKR million)")
    ax.set_title("Tuned XGBoost: predicted vs actual")
    save(fig, "predicted_vs_actual.png")

    joblib.dump({"model": best, "low": bands[0.1], "high": bands[0.9], "features": FEATURES},
                MOD / "fair_price_lens_model.joblib", compress=3)
    json.dump({"best_params": search.best_params_, "test_metrics": m, "band_coverage_80": coverage,
               "band_median_width_pkr": width, "n_train": len(X_tr), "n_test": len(X_te)},
              open(RES / "summary.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
