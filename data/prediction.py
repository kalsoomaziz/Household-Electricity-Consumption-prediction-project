"""Make a prediction for one household day using the saved model."""
import joblib
import pandas as pd

MODEL_PATH = "models/linear_regression_model.pkl"

def predict_consumption(temperature, occupants, weekend):
    model = joblib.load(MODEL_PATH)
    sample = pd.DataFrame([{
        "Temperature": temperature,
        "Occupants": occupants,
        "Weekend": weekend
    }])
    prediction = model.predict(sample)[0]
    return max(0, float(prediction))

if __name__ == "__main__":
    temp = float(input("Enter temperature in Celsius: "))
    people = int(input("Enter number of household occupants: "))
    is_weekend = int(input("Weekend? Enter 1 for yes or 0 for no: "))
    result = predict_consumption(temp, people, is_weekend)
    print(f"Predicted electricity consumption: {result:.2f} kWh")
