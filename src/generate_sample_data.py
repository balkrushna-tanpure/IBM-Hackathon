from __future__ import annotations

from pathlib import Path

import pandas as pd


def generate_sample_data(path: str | Path | None = None, periods: int = 104) -> pd.DataFrame:
    """Generate synthetic weekly demand and inventory data for a food-delivery supplier."""
    dates = pd.date_range(start="2022-01-01", periods=periods, freq="W")
    base_demand = 250
    seasonal_component = 45 * (1 + (dates.month % 6) / 12)
    trend_component = [base_demand + idx * 1.7 for idx in range(periods)]
    weekly_noise = [((idx % 5) * 8) + ((idx % 3) * 5) for idx in range(periods)]

    demand = [max(80, int(round(trend_component[i] + seasonal_component[i] + weekly_noise[i]))) for i in range(periods)]
    inventory = [max(120, int(round(d * 1.25 + (12 if i % 2 else 0)))) for i, d in enumerate(demand)]

    data = pd.DataFrame({
        "date": dates,
        "demand": demand,
        "inventory_on_hand": inventory,
    })

    if path is not None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(output_path, index=False)

    return data


if __name__ == "__main__":
    generate_sample_data("data/raw_material_demand.csv")
    print("Synthetic demand data generated at data/raw_material_demand.csv")
