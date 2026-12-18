# Household Electricity Consumption Prediction Using Machine Learning

## Project overview
This beginner-level supervised machine learning project estimates daily household electricity consumption in kWh using temperature, number of occupants, and a weekend indicator.

**Dataset note:** The included 1,000-row dataset is synthetic (computer-generated for learning and demonstration). It is not collected from a real household or electricity provider. Results should not be presented as real-world utility performance.

## Project structure
- `data/raw/electricity_data.csv` — generated sample dataset
- `notebooks/electricity_prediction.ipynb` — complete step-by-step Google Colab/Jupyter notebook
- `src/data_generation.py` — creates the synthetic dataset
- `src/data_analysis.py` — prints data summaries and saves charts
- `src/model_training.py` — trains and evaluates Linear Regression
- `src/prediction.py` — predicts consumption for a new example
- `models/` — saved trained model
- `reports/` — metrics, predictions, and charts

## How to run in Google Colab
1. Upload `electricity_prediction.ipynb` to Google Colab, or open it from GitHub.
2. Run the notebook cells from top to bottom.
3. The notebook creates the dataset, explores it, trains the model, evaluates it, and demonstrates a prediction.

## How to run on a computer
Install dependencies:
```bash
pip install -r requirements.txt
```
Run these commands from the project root:
```bash
python src/data_generation.py
python src/data_analysis.py
python src/model_training.py
python src/prediction.py
```

## Method
- Learning type: supervised learning
- Task: regression
- Algorithm: Linear Regression
- Input features: Temperature, Occupants, Weekend
- Target: Electricity_Units
- Split: first 80% of dates for training and final 20% for testing (no shuffling)
- Evaluation: MAE, MSE, RMSE, and R-squared

## Limitations
The data is synthetic and simplified. Real electricity use also depends on appliance types, usage hours, building size, insulation, and other factors. This educational model should not be used for billing or operational decisions.
