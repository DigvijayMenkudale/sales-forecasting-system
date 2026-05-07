# Sales Forecasting System

## Project Overview

This project is a forecasting system built to analyze historical sales data and generate future sales predictions for different states.
The system trains multiple forecasting models, compares their performance, selects the best-performing model, and provides predictions through a REST API.

The project is designed using a modular backend structure to simulate a real forecasting service workflow.

---

# Features

* Data preprocessing and cleaning
* Feature engineering for time-series forecasting
* Multiple forecasting models:

  * XGBoost
  * Prophet
  * SARIMA
  * LSTM
* Model evaluation using RMSE and MAE
* Automatic best model selection
* Real-time prediction API using FastAPI
* Swagger/OpenAPI documentation
* Forecast generation for next 8 weeks for each state
* Forecast export to CSV format
* Modular backend-style project structure

---

# Project Structure

```bash
forecasting-system/
│
├── api/
│   └── app.py
│
├── data/
│   └── Forecasting Case- Study.xlsx
│
├── models/
│   ├── xgb_model.pkl
│   ├── prophet_model.pkl
│   ├── sarima_model.pkl
│   └── lstm_model.h5
│
├── outputs/
│   ├── model_comparison.csv
│   └── state_8_week_forecast.csv
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   ├── forecast.py
│   ├── evaluate.py
│   └── utils.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

# Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Prophet
* Statsmodels
* TensorFlow / Keras
* FastAPI
* Uvicorn

---

# Forecasting Models

The following forecasting models were trained and evaluated:

| Model   | Purpose                             |
| ------- | ----------------------------------- |
| XGBoost | Machine learning forecasting        |
| Prophet | Trend and seasonality forecasting   |
| SARIMA  | Statistical time-series forecasting |
| LSTM    | Deep learning forecasting           |

---

# Model Comparison

All models were evaluated using:

* RMSE (Root Mean Squared Error)
* MAE (Mean Absolute Error)

The model with the lowest RMSE was selected as the best-performing model.

Final selected model:

* XGBoost

---

# Data Processing

The system performs:

* Missing value handling
* Date conversion
* Sorting and preprocessing
* Lag feature generation
* Rolling statistics creation
* Time-based feature extraction

---

# 8-Week Forecasting

The system generates future sales forecasts for all states for the next 8 weeks using the selected model.

Forecast results are saved in:

```bash
outputs/state_8_week_forecast.csv
```

---

# API Endpoints

## Home Endpoint

```http
GET /
```

Response:

```json
{
  "message": "Sales Forecasting API Running Successfully"
}
```

---

## Prediction Endpoint

```http
POST /predict
```

Sample Request:

```json
{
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
```

Sample Response:

```json
{
  "predicted_sales": 126511608
}
```

---

# Running the Project

## Step 1: Create Virtual Environment

```bash
python -m venv venv
```

---

## Step 2: Activate Environment

### Windows

```bash
venv\Scripts\activate
```

---

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 4: Run Training Pipeline

```bash
python main.py
```

---

## Step 5: Run FastAPI Server

```bash
uvicorn api.app:app --reload
```

---

# Swagger API Documentation

After starting the FastAPI server, open:

```bash
http://127.0.0.1:8000/docs
```

---

# Output Files

| File                      | Description                     |
| ------------------------- | ------------------------------- |
| model_comparison.csv      | Model evaluation comparison     |
| state_8_week_forecast.csv | Forecast results for all states |

---

# Future Improvements

* Dynamic model selection during inference
* Improved state-wise model training
* Enhanced forecasting horizon support
* Cloud deployment integration
* Automated monitoring and logging

---

# Conclusion

This project demonstrates a complete forecasting workflow including preprocessing, model training, evaluation, forecasting, and API deployment using a modular backend structure.
