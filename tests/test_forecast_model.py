import pandas as pd

from src.forecast_model import prepare_time_series_data, train_forecast_model, forecast_next_weeks


def test_prepare_time_series_data_generates_expected_columns():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=20, freq="W"),
            "demand": [100, 110, 120, 130, 140, 150, 160, 155, 165, 170, 180, 190, 200, 210, 215, 225, 230, 240, 250, 260],
            "inventory_on_hand": [200, 210, 205, 215, 220, 230, 235, 240, 245, 250, 248, 255, 260, 270, 275, 280, 285, 290, 295, 300],
        }
    )

    processed = prepare_time_series_data(df)

    assert {"date", "demand", "inventory_on_hand", "week_of_year", "is_weekend"}.issubset(processed.columns)
    assert processed["date"].is_monotonic_increasing
    assert processed.isna().sum().sum() == 0


def test_model_and_forecast_return_valid_output():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=52, freq="W"),
            "demand": [120 + i * 2 for i in range(52)],
            "inventory_on_hand": [250 + i for i in range(52)],
        }
    )

    model = train_forecast_model(df)
    forecast = forecast_next_weeks(model, df, horizon=4)

    assert len(forecast) == 4
    assert all(value >= 0 for value in forecast["predicted_demand"])
    assert forecast["date"].nunique() == 4
