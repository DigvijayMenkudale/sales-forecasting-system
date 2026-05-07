import joblib
import pandas as pd
import holidays


# =========================
# LOAD BEST MODEL
# =========================

MODEL_PATH = "models/xgb_model.pkl"

model = joblib.load(MODEL_PATH)


# =========================
# FORECAST FUNCTION
# =========================

def predict_sales(input_data):

    """
    Predict sales using trained XGBoost model
    """

    # Convert dictionary to DataFrame
    input_df = pd.DataFrame([input_data])

    # Generate prediction
    prediction = model.predict(input_df)

    # Return prediction
    return float(prediction[0])


def forecast_next_8_weeks_by_state(df, weeks=8):

    """
    Forecast next 8 weeks of sales for each state using trained XGBoost model
    """

    feature_columns = [
        "lag_1",
        "lag_7",
        "lag_30",
        "rolling_mean_7",
        "rolling_std_7",
        "day_of_week",
        "month",
        "week_of_year",
        "quarter",
        "year",
        "is_holiday"
    ]

    us_holidays = holidays.US()

    forecast_rows = []

    df = df.sort_values(["State", "Date"])

    for state, state_df in df.groupby("State"):

        state_df = state_df.sort_values("Date")

        sales_history = state_df["Sales"].tolist()

        last_date = state_df["Date"].max()

        for week_number in range(1, weeks + 1):

            forecast_date = last_date + pd.Timedelta(weeks=week_number)

            input_data = {
                "lag_1": sales_history[-1],
                "lag_7": sales_history[-7],
                "lag_30": sales_history[-30],
                "rolling_mean_7": pd.Series(sales_history[-7:]).mean(),
                "rolling_std_7": pd.Series(sales_history[-7:]).std(),
                "day_of_week": forecast_date.dayofweek,
                "month": forecast_date.month,
                "week_of_year": int(forecast_date.isocalendar().week),
                "quarter": forecast_date.quarter,
                "year": forecast_date.year,
                "is_holiday": 1 if forecast_date in us_holidays else 0
            }

            input_df = pd.DataFrame([input_data], columns=feature_columns)

            prediction = float(model.predict(input_df)[0])

            forecast_rows.append({
                "State": state,
                "Forecast_Date": forecast_date,
                "Forecast_Week": week_number,
                "Predicted_Sales": prediction,
                "Model": "XGBoost"
            })

            sales_history.append(prediction)

    return pd.DataFrame(forecast_rows)
