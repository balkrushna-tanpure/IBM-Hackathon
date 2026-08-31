from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.forecast_model import forecast_next_weeks, prepare_time_series_data, train_forecast_model


DATA_PATH = Path("data/raw_material_demand.csv")


@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        from src.generate_sample_data import generate_sample_data

        generate_sample_data(DATA_PATH)
    return pd.read_csv(DATA_PATH)


st.set_page_config(page_title="Food Demand Forecasting", layout="wide")
st.title("Perishable Raw Material Demand Forecast Dashboard")

raw_df = load_data()
prepared = prepare_time_series_data(raw_df)
model = train_forecast_model(prepared)
forecast = forecast_next_weeks(model, prepared, horizon=6)

st.subheader("Demand overview")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Average weekly demand", f"{prepared['demand'].mean():.0f} units")
with col2:
    st.metric("Peak demand", f"{prepared['demand'].max():.0f} units")
with col3:
    st.metric("Latest inventory", f"{prepared['inventory_on_hand'].iloc[-1]:.0f} units")

st.subheader("Forecast for the next 6 weeks")
st.dataframe(forecast, use_container_width=True)

st.subheader("Trend chart")
chart_df = prepared[["date", "demand"]].copy()
chart_df["date"] = pd.to_datetime(chart_df["date"])
forecast_chart = forecast[["date", "predicted_demand"]].rename(columns={"predicted_demand": "demand"})
combined = pd.concat([chart_df, forecast_chart], ignore_index=True)
combined = combined.sort_values("date")
st.line_chart(combined.set_index("date"))

st.sidebar.header("Forecast settings")
horizon = st.sidebar.slider("Prediction horizon (weeks)", min_value=1, max_value=12, value=6)
if st.sidebar.button("Refresh forecast"):
    st.rerun()

st.sidebar.write("Model: Linear Regression on lagged demand, rolling trend, inventory, and seasonal variables.")
