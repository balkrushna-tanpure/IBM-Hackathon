from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "rolling_mean_3",
    "inventory_on_hand",
    "week_of_year",
    "is_weekend",
]


def prepare_time_series_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and enrich the raw material demand dataset for forecasting."""
    if df is None or df.empty:
        raise ValueError("Input data is empty.")

    data = df.copy()
    if "date" not in data.columns:
        raise ValueError("Input data must include a 'date' column.")
    if "demand" not in data.columns:
        raise ValueError("Input data must include a 'demand' column.")

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    if data.empty:
        raise ValueError("No valid dates were found after parsing the 'date' column.")

    data["demand"] = pd.to_numeric(data["demand"], errors="coerce")
    if "inventory_on_hand" in data.columns:
        data["inventory_on_hand"] = pd.to_numeric(data["inventory_on_hand"], errors="coerce")
    else:
        data["inventory_on_hand"] = 0.0

    data["week_of_year"] = data["date"].dt.isocalendar().week.astype(int)
    data["is_weekend"] = data["date"].dt.dayofweek.isin([5, 6]).astype(int)

    data["lag_1"] = data["demand"].shift(1).bfill()
    data["lag_2"] = data["demand"].shift(2).bfill()
    data["rolling_mean_3"] = data["demand"].shift(1).rolling(window=3, min_periods=1).mean().bfill()
    data["inventory_on_hand"] = data["inventory_on_hand"].bfill().ffill().fillna(0.0)
    data["demand"] = data["demand"].bfill().ffill().fillna(0.0)
    data["lag_1"] = data["lag_1"].bfill().ffill().fillna(0.0)
    data["lag_2"] = data["lag_2"].bfill().ffill().fillna(0.0)
    data["rolling_mean_3"] = data["rolling_mean_3"].bfill().ffill().fillna(0.0)

    return data


def train_forecast_model(df: pd.DataFrame) -> LinearRegression:
    """Train a linear regression forecasting model using recent demand and inventory trends."""
    prepared = prepare_time_series_data(df)
    X = prepared[FEATURE_COLUMNS]
    y = prepared["demand"]

    model = LinearRegression()
    model.fit(X, y)
    model.feature_columns_ = FEATURE_COLUMNS
    model.training_history_ = prepared
    return model


def forecast_next_weeks(model: LinearRegression, df: pd.DataFrame, horizon: int = 4) -> pd.DataFrame:
    """Generate a future-demand forecast for the next `horizon` weeks."""
    if horizon <= 0:
        raise ValueError("The horizon must be a positive integer.")

    prepared = prepare_time_series_data(df)
    last_date = prepared["date"].iloc[-1]
    history = prepared["demand"].tolist()
    future_rows = []

    for step in range(1, horizon + 1):
        forecast_date = last_date + pd.DateOffset(weeks=step)
        lag_1 = history[-1]
        lag_2 = history[-2] if len(history) >= 2 else history[-1]
        rolling_mean_3 = float(np.mean(history[-3:])) if len(history) >= 1 else 0.0
        inventory_on_hand = float(prepared["inventory_on_hand"].iloc[-1])
        week_of_year = int(forecast_date.isocalendar().week)
        is_weekend = int(forecast_date.dayofweek >= 5)

        feature_vector = np.array(
            [[lag_1, lag_2, rolling_mean_3, inventory_on_hand, week_of_year, is_weekend]],
            dtype=float,
        )
        prediction = float(model.predict(feature_vector)[0])
        prediction = max(0.0, prediction)

        future_rows.append(
            {
                "date": forecast_date,
                "predicted_demand": round(prediction, 2),
                "inventory_on_hand": round(inventory_on_hand, 2),
                "week_of_year": week_of_year,
                "is_weekend": is_weekend,
            }
        )

        history.append(prediction)

    return pd.DataFrame(future_rows)
