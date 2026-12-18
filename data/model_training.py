"""Train and evaluate a Linear Regression model using a chronological split."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/raw/electricity_data.csv"
MODEL_PATH = "models/linear_regression_model.pkl"
METRICS_PATH = "reports/metrics.json"

def train_model(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    features = ["Temperature", "Occupants", "Weekend"]
    target = "Electricity_Units"

    # Keep chronological order: earlier records train, later records test.
    split_index = int(len(df) * 0.80)
    train_data = df.iloc[:split_index]
    test_data = df.iloc[split_index:]
    X_train, y_train = train_data[features], train_data[target]
    X_test, y_test = test_data[features], test_data[target]

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    metrics = {
        "MAE": round(float(mean_absolute_error(y_test, predictions)), 3),
        "MSE": round(float(mse), 3),
        "RMSE": round(float(mse ** 0.5), 3),
        "R2": round(float(r2_score(y_test, predictions)), 3),
        "training_records": int(len(train_data)),
        "testing_records": int(len(test_data))
    }

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    results = test_data[["Date", target]].copy()
    results["Predicted_Units"] = predictions.round(2)
    results.to_csv("reports/predictions.csv", index=False)

    print("Model training completed.")
    print("Evaluation results:", metrics)
    print(f"Model saved to {MODEL_PATH}")
    return model, metrics, results

if __name__ == "__main__":
    train_model()
