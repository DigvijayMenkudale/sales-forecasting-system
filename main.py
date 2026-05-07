from src.preprocessing import load_and_preprocess_data
from src.feature_engineering import create_features
from src.train_models import (
    train_xgboost_model,
    train_prophet_model,
    train_sarima_model,
    train_lstm_model
)


print("MAIN FILE RUNNING")


# =========================
# LOAD DATA
# =========================

df = load_and_preprocess_data(
    r"D:\forecasting-system\data\Forecasting Case- Study.xlsx"
)

print("\nDATA LOADED SUCCESSFULLY")


# =========================
# FEATURE ENGINEERING
# =========================

df = create_features(df)

print("\nFEATURE ENGINEERING COMPLETED")


# =========================
# TRAIN XGBOOST MODEL
# =========================

results = train_xgboost_model(df)

print("\nXGBOOST MODEL TRAINED SUCCESSFULLY")

print("\nMODEL RESULTS:\n")

print(results)

# =========================
# TRAIN PROPHET MODEL
# =========================

prophet_results = train_prophet_model(df)

print("\nPROPHET MODEL TRAINED SUCCESSFULLY")

print("\nPROPHET RESULTS:\n")

print(prophet_results)

# =========================
# TRAIN SARIMA MODEL
# =========================

sarima_results = train_sarima_model(df)

print("\nSARIMA MODEL TRAINED SUCCESSFULLY")

print("\nSARIMA RESULTS:\n")

print(sarima_results)

# =========================
# TRAIN LSTM MODEL
# =========================

lstm_results = train_lstm_model(df)

print("\nLSTM MODEL TRAINED SUCCESSFULLY")

print("\nLSTM RESULTS:\n")

print(lstm_results)

import pandas as pd
import os


# =========================
# CREATE OUTPUT DIRECTORY
# =========================

os.makedirs("outputs", exist_ok=True)


# =========================
# MODEL COMPARISON
# =========================

all_results = [
    results,
    prophet_results,
    sarima_results,
    lstm_results
]

comparison_df = pd.DataFrame(all_results)

comparison_df = comparison_df.sort_values("rmse")


print("\nMODEL COMPARISON TABLE:\n")

print(comparison_df)


# =========================
# SAVE COMPARISON CSV
# =========================

comparison_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# =========================
# BEST MODEL SELECTION
# =========================

best_model = comparison_df.iloc[0]

print("\nBEST MODEL SELECTED:\n")

print(best_model)


from src.forecast import (
    predict_sales,
    forecast_next_8_weeks_by_state
)


# =========================
# SAMPLE FORECAST INPUT
# =========================

sample_input = {
    "lag_1": 130000000,
    "lag_7": 125000000,
    "lag_30": 128000000,
    "rolling_mean_7": 127000000,
    "rolling_std_7": 5000000,
    "day_of_week": 2,
    "month": 5,
    "week_of_year": 20,
    "quarter": 2,
    "year": 2025,
    "is_holiday": 0
}


# =========================
# GENERATE FORECAST
# =========================

prediction = predict_sales(sample_input)

print("\nSALES FORECAST:\n")

print(prediction)


# =========================
# 8-WEEK STATE FORECAST
# =========================

state_forecast_df = forecast_next_8_weeks_by_state(df)

state_forecast_df.to_csv(
    "outputs/state_8_week_forecast.csv",
    index=False
)

print("\n8-WEEK STATE FORECAST SAVED TO outputs/state_8_week_forecast.csv")
