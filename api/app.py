from fastapi import FastAPI
from pydantic import BaseModel

from src.forecast import predict_sales


# =========================
# CREATE FASTAPI APP
# =========================

app = FastAPI(
    title="Sales Forecasting API",
    description="Machine Learning Forecasting System",
    version="1.0"
)


# =========================
# INPUT SCHEMA
# =========================

class ForecastInput(BaseModel):

    lag_1: float
    lag_7: float
    lag_30: float
    rolling_mean_7: float
    rolling_std_7: float
    day_of_week: int
    month: int
    week_of_year: int
    quarter: int
    year: int
    is_holiday: int


# =========================
# HOME ROUTE
# =========================

@app.get("/")

def home():

    return {
        "message": "Sales Forecasting API Running Successfully"
    }


# =========================
# PREDICTION ROUTE
# =========================

@app.post("/predict")

def forecast(input_data: ForecastInput):

    prediction = predict_sales(
        input_data.dict()
    )

    return {
        "predicted_sales": prediction
    }