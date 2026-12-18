"""Generate a clearly labeled synthetic household electricity dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate_dataset(output_path="data/raw/electricity_data.csv", n_days=1000, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    day = np.arange(n_days)
    temperature = 25 + 10*np.sin(2*np.pi*day/365) + np.random.normal(0, 3, n_days)
    temperature = np.clip(temperature, 5, 45)
    occupants = np.random.randint(2, 7, n_days)
    weekend = (dates.dayofweek >= 5).astype(int)
    units = (5 + occupants*1.5 + np.maximum(temperature-25, 0)*0.4
             + np.maximum(18-temperature, 0)*0.2 + weekend*2
             + np.random.normal(0, 1.5, n_days))
    units = np.maximum(units, 1)
    data = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Temperature": np.round(temperature, 2),
        "Occupants": occupants,
        "Weekend": weekend,
        "Electricity_Units": np.round(units, 2)
    })
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    print(f"Saved {len(data)} records to {path}")
    return data

if __name__ == "__main__":
    generate_dataset()
