import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from xgboost import XGBRegressor
from prophet import Prophet
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ==================================================
# XGBOOST MODEL
# ==================================================

def train_xgboost_model(df):

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Sort data
    df = df.sort_values("Date")

    # Feature columns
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

    target_column = "Sales"

    # Time-series split
    split_index = int(len(df) * 0.8)

    train_df = df.iloc[:split_index]

    valid_df = df.iloc[split_index:]

    X_train = train_df[feature_columns]
    y_train = train_df[target_column]

    X_valid = valid_df[feature_columns]
    y_valid = valid_df[target_column]

    # Train model
    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_valid)

    # Evaluation
    rmse = np.sqrt(
        mean_squared_error(y_valid, predictions)
    )

    mae = mean_absolute_error(
        y_valid,
        predictions
    )

    # Save model
    model_path = "models/xgb_model.pkl"

    joblib.dump(model, model_path)

    # Results
    results = {
        "model_name": "XGBoost",
        "rmse": float(rmse),
        "mae": float(mae),
        "model_path": model_path
    }

    return results


# ==================================================
# PROPHET MODEL
# ==================================================

def train_prophet_model(df):

    # Sort data
    df = df.sort_values("Date")

    # Prepare Prophet dataframe
    prophet_df = df[["Date", "Sales"]].copy()

    prophet_df.columns = ["ds", "y"]

    # Time-series split
    split_index = int(len(prophet_df) * 0.8)

    train_df = prophet_df.iloc[:split_index]

    valid_df = prophet_df.iloc[split_index:]

    # Train Prophet model
    model = Prophet()

    model.fit(train_df)

    # Future dataframe
    future = model.make_future_dataframe(
        periods=len(valid_df),
        freq="D"
    )

    forecast = model.predict(future)

    predictions = forecast["yhat"].tail(len(valid_df)).values

    # Evaluation
    rmse = np.sqrt(
        mean_squared_error(valid_df["y"], predictions)
    )

    mae = mean_absolute_error(
        valid_df["y"],
        predictions
    )

    # Save model
    model_path = "models/prophet_model.pkl"

    joblib.dump(model, model_path)

    # Results
    results = {
        "model_name": "Prophet",
        "rmse": float(rmse),
        "mae": float(mae),
        "model_path": model_path
    }

    return results


# ==================================================
# SARIMA MODEL
# ==================================================

def train_sarima_model(df):

    # Sort data
    df = df.sort_values("Date")

    # Create datetime index
    sarima_df = df[["Date", "Sales"]].copy()

    sarima_df.set_index("Date", inplace=True)

    sales_data = sarima_df["Sales"]

    # Time-series split
    split_index = int(len(sales_data) * 0.8)

    train_data = sales_data.iloc[:split_index]

    valid_data = sales_data.iloc[split_index:]

    # Train SARIMA model
    model = SARIMAX(
        train_data,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model_fit = model.fit(disp=False)

    # Forecast
    predictions = model_fit.forecast(
        steps=len(valid_data)
    )

    # Evaluation
    rmse = np.sqrt(
        mean_squared_error(valid_data, predictions)
    )

    mae = mean_absolute_error(
        valid_data,
        predictions
    )

    # Save model
    model_path = "models/sarima_model.pkl"

    joblib.dump(model_fit, model_path)

    # Results
    results = {
        "model_name": "SARIMA",
        "rmse": float(rmse),
        "mae": float(mae),
        "model_path": model_path
    }

    return results

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    LSTM,
    Dense
)


# ==================================================
# LSTM MODEL
# ==================================================

def train_lstm_model(df):

    # Sort data
    df = df.sort_values("Date")

    # Use sales column only
    sales_data = df["Sales"].values.reshape(-1, 1)

    # Scale data
    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(sales_data)

    # Create sequences
    sequence_length = 7

    X = []
    y = []

    for i in range(sequence_length, len(scaled_data)):

        X.append(
            scaled_data[i-sequence_length:i]
        )

        y.append(
            scaled_data[i]
        )

    X = np.array(X)
    y = np.array(y)

    # Train validation split
    split_index = int(len(X) * 0.8)

    X_train = X[:split_index]
    X_valid = X[split_index:]

    y_train = y[:split_index]
    y_valid = y[split_index:]

    # Build LSTM model
    model = Sequential()

    model.add(
        LSTM(
            50,
            activation="relu",
            input_shape=(sequence_length, 1)
        )
    )

    model.add(Dense(1))

    # Compile model
    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # Train model
    model.fit(
        X_train,
        y_train,
        epochs=5,
        batch_size=32,
        verbose=1
    )

    # Predictions
    predictions = model.predict(X_valid)

    # Inverse transform
    predictions = scaler.inverse_transform(
        predictions
    )

    y_valid_actual = scaler.inverse_transform(
        y_valid
    )

    # Evaluation
    rmse = np.sqrt(
        mean_squared_error(
            y_valid_actual,
            predictions
        )
    )

    mae = mean_absolute_error(
        y_valid_actual,
        predictions
    )

    # Save model
    model_path = "models/lstm_model.h5"

    model.save(model_path)

    # Results
    results = {
        "model_name": "LSTM",
        "rmse": float(rmse),
        "mae": float(mae),
        "model_path": model_path
    }

    return results