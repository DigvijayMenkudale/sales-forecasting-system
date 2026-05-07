import pandas as pd


def load_and_preprocess_data(file_path):

    # =========================
    # LOAD DATA
    # =========================
    df = pd.read_excel(file_path)

    # =========================
    # VALIDATE REQUIRED COLUMNS
    # =========================
    required_columns = ["State", "Date", "Total"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # =========================
    # RENAME COLUMN
    # =========================
    df.rename(columns={"Total": "Sales"}, inplace=True)

    # =========================
    # CONVERT DATE COLUMN
    # =========================
    df["Date"] = pd.to_datetime(df["Date"])

    # =========================
    # SORT VALUES
    # =========================
    df = df.sort_values(["State", "Date"])

    # =========================
    # HANDLE MISSING VALUES
    # =========================
    df["Sales"] = df.groupby("State")["Sales"].transform(
        lambda x: x.ffill()
    )

    df["Sales"] = df.groupby("State")["Sales"].transform(
        lambda x: x.bfill()
    )

    # =========================
    # REMOVE DUPLICATES
    # =========================
    df.drop_duplicates(inplace=True)

    # =========================
    # RESET INDEX
    # =========================
    df.reset_index(drop=True, inplace=True)

    return df