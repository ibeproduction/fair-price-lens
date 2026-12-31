"""Fair Price Lens: Streamlit app.

Run from the project folder:  streamlit run app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fair_price import DATA_PATH, REFERENCE_YEAR, check_deal, estimate, explain, load_model  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
CHART_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="Fair Price Lens", page_icon="🚗", layout="wide")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_data():
    return pd.read_csv(DATA_PATH)


def money(value):
    """Format rupees the way car prices are quoted in Pakistan."""
    if value >= 9_995_000:
        return f"PKR {value / 10_000_000:.2f} crore"
    return f"PKR {value / 100_000:.1f} lakh"


def style(fig, x_title, y_title, height=380):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white", font=dict(color=INK, size=13),
        xaxis=dict(title=x_title, gridcolor=GRID, zerolinecolor=MUTED, color=MUTED),
        yaxis=dict(title=y_title, gridcolor=GRID, zerolinecolor=MUTED, color=MUTED),
    )
    return fig


def common_first(series):
    """Values seen in the data, most common first, so the default is a sensible one."""
    return series.value_counts().index.tolist()


def estimate_tab(df):
    st.subheader("Describe the car")
    c1, c2, c3 = st.columns(3)
    make = c1.selectbox("Make", common_first(df["make"]))
    make_model = c1.selectbox("Model", common_first(df.loc[df["make"] == make, "make_model"]))
    cars = df[df["make_model"] == make_model]
    years = sorted(cars["year"].unique().tolist(), reverse=True)
    year = c1.selectbox("Model year", years, index=years.index(int(cars["year"].median()))
                        if int(cars["year"].median()) in years else 0)
    # Only offer options that exist for this model, so the estimate rests on real examples.
    engine = c2.selectbox("Engine (cc)", common_first(cars.loc[cars["year"] == year, "engine_cc"]))
    same = cars[(cars["year"] == year) & (cars["engine_cc"] == engine)]
    mileage = c2.number_input("Mileage (km)", 100, 500_000, int(same["mileage_km"].median()), step=1_000)
    transmission = c2.selectbox("Transmission", common_first(cars["transmission"]))
    fuel = c3.selectbox("Fuel", common_first(cars["fuel"]))
    city = c3.selectbox("City", common_first(df["city"]))
    asking = c3.number_input("Asking price in PKR (optional)", 0, 200_000_000, 0, step=50_000,
                             help="Type a seller's price to check if it is fair.")
    with st.expander("More details"):
        d1, d2, d3, d4 = st.columns(4)
        body = d1.selectbox("Body type", common_first(cars["body"]))
        color = d2.selectbox("Colour", common_first(df["color"]))
        assembly = d3.selectbox("Assembly", common_first(cars["assembly"]))
        registered = d4.selectbox("Registered", ["Yes", "No"])

    car = {
        "make": make, "make_model": make_model, "year": int(year), "mileage_km": int(mileage),
        "engine_cc": int(engine), "fuel": fuel, "transmission": transmission, "body": body, "city": city,
        "color": color, "is_imported": int(assembly == "Imported"), "is_registered": int(registered == "Yes"),
    }
    bundle = get_model()
    result = estimate(bundle, car)

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Estimated fair price", money(result["price"]))
    m2.metric("Likely range", f"{money(result['low'])} to {money(result['high']).removeprefix('PKR ')}")
    if asking:
        deal = check_deal(asking, result)
        gap = f"{abs(deal['diff_pct']):.0f}% {'above' if deal['diff_pct'] >= 0 else 'below'} the estimate"
        if deal["verdict"] == "below":
            st.success(f"**Below the likely range.** The asking price is {gap}. It could be a good deal, "
                       "but check the car's condition first.", icon="✅")
        elif deal["verdict"] == "above":
            st.error(f"**Above the likely range.** The asking price is {gap}, so there is room to negotiate.",
                     icon="⚠️")
        else:
            st.info(f"**A fair price.** The asking price is {gap} and inside the likely range.", icon="👍")

    close = cars[(cars["year"] - year).abs() <= 1]
    if len(close) < 20:
        st.warning(f"There are only {len(close)} similar ads in the data, so treat this estimate with care.",
                   icon="⚠️")
    st.caption(f"Prices are at {REFERENCE_YEAR} levels, because the ads are from {REFERENCE_YEAR}. "
               f"The data has {len(close):,} ads for this model within one year of {year}.")

    st.subheader("Why this price?")
    base, factors = explain(bundle, car)
    st.write(f"The model starts from a typical price of {money(base)}. "
             "Each bar shows how much one factor raises or lowers the price of this car.")
    top = factors.head(8).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["effect_pct"], y=top["factor"], orientation="h",
        marker_color=[BLUE if v >= 0 else ORANGE for v in top["effect_pct"]],
        text=[f"{v:+.1f}%" for v in top["effect_pct"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+.1f}%<extra></extra>",
    ))
    pad = 0.18 * max(top["effect_pct"].abs().max(), 1)
    style(fig, "Effect on price (%)", None)
    fig.update_xaxes(range=[min(top["effect_pct"].min(), 0) - pad, max(top["effect_pct"].max(), 0) + pad])
    st.plotly_chart(fig, config=CHART_CONFIG)
    st.caption("Blue raises the price and orange lowers it. The effects multiply together, they do not add up.")


def market_tab(df):
    c1, c2 = st.columns(2)
    make = c1.selectbox("Brand", ["All brands"] + common_first(df["make"]), key="market_make")
    view = df if make == "All brands" else df[df["make"] == make]
    if make != "All brands":
        model = c2.selectbox("Car model", ["All models"] + common_first(view["make_model"]), key="market_model")
        if model != "All models":
            view = view[view["make_model"] == model]

    m1, m2, m3 = st.columns(3)
    m1.metric("Ads", f"{len(view):,}")
    m2.metric("Median price", money(view["price_pkr"].median()))
    m3.metric("Median mileage", f"{view['mileage_km'].median():,.0f} km")

    left, right = st.columns(2)
    with left:
        st.markdown("**Median price by car age**")
        by_age = view.groupby("car_age")["price_pkr"].agg(["median", "size"]).query("size >= 5").reset_index()
        fig = go.Figure(go.Scatter(
            x=by_age["car_age"], y=by_age["median"] / 1e5, mode="lines+markers",
            line=dict(color=BLUE, width=2), marker=dict(size=8), customdata=by_age["size"],
            hovertemplate="%{x} years old<br>PKR %{y:.1f} lakh<br>%{customdata:,} ads<extra></extra>"))
        st.plotly_chart(style(fig, "Age in years", "PKR lakh"), config=CHART_CONFIG)
    with right:
        st.markdown("**Median price by mileage**")
        edges = [0, 25_000, 50_000, 75_000, 100_000, 125_000, 150_000, 200_000, 500_000]
        labels = ["0-25", "25-50", "50-75", "75-100", "100-125", "125-150", "150-200", "200+"]
        bands = pd.cut(view["mileage_km"], edges, labels=labels)
        by_km = view.groupby(bands, observed=True)["price_pkr"].agg(["median", "size"]).query("size >= 5")
        fig = go.Figure(go.Bar(
            x=by_km.index.astype(str), y=by_km["median"] / 1e5, marker_color=BLUE, customdata=by_km["size"],
            hovertemplate="%{x} thousand km<br>PKR %{y:.1f} lakh<br>%{customdata:,} ads<extra></extra>"))
        style(fig, "Mileage (thousand km)", "PKR lakh")
        fig.update_xaxes(type="category")
        st.plotly_chart(fig, config=CHART_CONFIG)
    st.caption("Groups with fewer than 5 ads are left out.")

    group, title = ("make", "brand") if make == "All brands" else ("make_model", "model")
    source = df if make == "All brands" else df[df["make"] == make]
    by_group = source.groupby(group)["price_pkr"].agg(["median", "size"]).nlargest(15, "size").sort_values("median")
    st.markdown(f"**Median price by {title}** (the most advertised, up to 15)")
    fig = go.Figure(go.Bar(
        x=by_group["median"] / 1e5, y=by_group.index, orientation="h", marker_color=BLUE,
        customdata=by_group["size"],
        hovertemplate="%{y}<br>PKR %{x:.1f} lakh<br>%{customdata:,} ads<extra></extra>"))
    st.plotly_chart(style(fig, "PKR lakh", None, height=140 + 24 * len(by_group)), config=CHART_CONFIG)


def model_tab():
    board = pd.read_csv(ROOT / "results" / "model_comparison.csv")
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    st.subheader("Model comparison")
    st.write(f"Every model was trained on {summary['n_train']:,} ads and tested on {summary['n_test']:,} ads "
             "it had never seen. The app uses the tuned XGBoost model.")
    st.dataframe(
        board[["model", "R2", "MAE_PKR", "RMSE_PKR", "MAPE_%"]], hide_index=True,
        column_config={
            "model": "Model",
            "R2": st.column_config.NumberColumn("R² (higher is better)", format="%.3f"),
            "MAE_PKR": st.column_config.NumberColumn("MAE (PKR)", format="localized", step=1),
            "RMSE_PKR": st.column_config.NumberColumn("RMSE (PKR)", format="localized", step=1),
            "MAPE_%": st.column_config.NumberColumn("MAPE", format="%.1f%%"),
        })
    st.write(f"The likely range is meant to hold 80% of real prices. On the test ads it held "
             f"**{summary['band_coverage_80']:.0%}**, so it is a little too narrow.")
    c1, c2 = st.columns(2)
    c1.image(ROOT / "results" / "feature_importance.png", caption="What drives the price across all cars")
    c2.image(ROOT / "results" / "predicted_vs_actual.png", caption="Predicted and actual prices, test ads", width=460)


def main():
    df = get_data()
    st.title("Fair Price Lens")
    st.write(f"Find the fair price of a used car in Pakistan. Based on {len(df):,} real PakWheels ads.")
    tab1, tab2, tab3, tab4 = st.tabs(["Price estimate", "Market explorer", "Model results", "About"])
    with tab1:
        estimate_tab(df)
    with tab2:
        market_tab(df)
    with tab3:
        model_tab()
    with tab4:
        st.markdown(f"""
**What it does.** Fair Price Lens estimates what a used car should cost, shows a likely range, explains the
estimate, and checks whether a seller's price is fair.

**What to keep in mind**
- The model learned from **asking prices**, not final sale prices.
- The ads are from **{REFERENCE_YEAR}**. Prices have changed since then.
- The data does not include the car's **condition**, such as accidents or repainting. Always inspect the car.

Built by Ibrahim Asim for the Machine Learning Project Challenge.
""")


main()
