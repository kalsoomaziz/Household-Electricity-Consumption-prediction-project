"""Inspect the dataset and create exploratory data analysis charts."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/raw/electricity_data.csv"
OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)

def analyze_data(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    print("\nFirst five rows:\n", df.head())
    print("\nDataset shape:", df.shape)
    print("\nSummary statistics:\n", df.describe())
    print("\nMissing values:\n", df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())

    sns.histplot(data=df, x="Electricity_Units", kde=True)
    plt.title("Distribution of Daily Electricity Consumption")
    plt.xlabel("Electricity consumption (kWh)")
    plt.tight_layout()
    plt.savefig(OUT/"consumption_distribution.png")
    plt.close()

    sns.scatterplot(data=df, x="Temperature", y="Electricity_Units", alpha=.6)
    plt.title("Temperature vs Electricity Consumption")
    plt.tight_layout()
    plt.savefig(OUT/"temperature_analysis.png")
    plt.close()

    sns.boxplot(data=df, x="Weekend", y="Electricity_Units")
    plt.title("Weekday vs Weekend Electricity Consumption")
    plt.xticks([0, 1], ["Weekday", "Weekend"])
    plt.tight_layout()
    plt.savefig(OUT/"weekend_comparison.png")
    plt.close()

    sns.heatmap(df[["Temperature", "Occupants", "Weekend", "Electricity_Units"]].corr(),
                annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUT/"correlation_heatmap.png")
    plt.close()
    print(f"\nCharts saved in {OUT}")

if __name__ == "__main__":
    analyze_data()
