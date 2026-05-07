import pandas as pd
import holidays


def create_features(df):

    # =========================
    # CREATE LAG FEATURES
    # =========================

    df["lag_1"] = df.groupby("State")["Sales"].shift(1)

    df["lag_7"] = df.groupby("State")["Sales"].shift(7)

    df["lag_30"] = df.groupby("State")["Sales"].shift(30)

    # =========================
    # CREATE ROLLING FEATURES
    # =========================

    df["rolling_mean_7"] = (
        df.groupby("State")["Sales"]
        .transform(lambda x: x.shift(1).rolling(window=7).mean())
    )

    df["rolling_std_7"] = (
        df.groupby("State")["Sales"]
        .transform(lambda x: x.shift(1).rolling(window=7).std())
    )

    # =========================
    # CREATE DATE FEATURES
    # =========================

    df["day_of_week"] = df["Date"].dt.dayofweek

    df["month"] = df["Date"].dt.month

    df["week_of_year"] = (
        df["Date"].dt.isocalendar().week.astype(int)
    )

    df["quarter"] = df["Date"].dt.quarter

    df["year"] = df["Date"].dt.year

    # =========================
    # HOLIDAY FEATURE
    # =========================

    us_holidays = holidays.US()

    df["is_holiday"] = df["Date"].apply(
        lambda x: 1 if x in us_holidays else 0
    )

    # =========================
    # REMOVE NULL VALUES
    # =========================

    df.dropna(inplace=True)

    # =========================
    # RESET INDEX
    # =========================

    df.reset_index(drop=True, inplace=True)

    return df
