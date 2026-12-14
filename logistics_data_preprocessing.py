"""
Yuva Intern Week 2
Data Collection, Cleaning and Preprocessing for Logistics Analysis

This script uses a small SYNTHETIC dataset for demonstration only.
It is not real company data.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def create_sample_data():
    """Create fictional logistics order records with intentional quality issues."""
    data = {
        "Order_Date": [
            "2026-02-01", "2026-02-02", "2026-02-03",
            "2026-02-04", "2026-02-05", "2026-02-06",
            "2026-02-07", "2026-02-08", "2026-02-09"
        ],
        "Product_ID": [
            "P101", "P102", "P101", "P103", "P102",
            "P104", "P101", "P103", "P104"
        ],
        "Transport_Mode": [
            "Road", "Air", "Road", "Rail", "Road",
            "Air", "Rail", "Road", "Air"
        ],
        "Units_Sold": [10, 15, 12, 8, 14, 20, 11, 9, 13],
        "Delivery_Days": [3, 2, np.nan, 5, 4, 2, 6, 4, 3],
        "Inventory_Level": [50, 60, 55, np.nan, 45, 30, 52, 48, 40],
        "Shipping_Cost": [120, 250, 130, 180, 240, 950, 160, 175, 260]
    }
    df = pd.DataFrame(data)

    # Add one exact duplicate intentionally for demonstration.
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    return df


def inspect_data(df):
    print("\\n--- FIRST ROWS ---")
    print(df.head())
    print("\\n--- DATA TYPES AND NON-NULL COUNTS ---")
    df.info()
    print("\\n--- SUMMARY ---")
    print(df.describe(include="all"))


def clean_data(df):
    df = df.copy()

    # Convert columns to suitable types.
    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"], errors="coerce"
    )

    numeric_cols = [
        "Units_Sold", "Delivery_Days",
        "Inventory_Level", "Shipping_Cost"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove exact duplicate rows.
    before = len(df)
    df = df.drop_duplicates().copy()
    print("\\nDuplicate rows removed:", before - len(df))

    # Treat impossible negative numeric values as missing for review.
    for col in numeric_cols:
        df.loc[df[col] < 0, col] = np.nan

    print("\\nMissing values before imputation:")
    print(df.isnull().sum())

    # Median imputation for numeric fields in this small demonstration.
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    print("\\nMissing values after imputation:")
    print(df.isnull().sum())

    return df, numeric_cols


def flag_outliers_iqr(df, column):
    """Add a boolean flag for IQR outliers; do not delete them automatically."""
    df = df.copy()
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    flag_col = column + "_Outlier"
    df[flag_col] = (df[column] < lower) | (df[column] > upper)

    print(f"\\n{column} IQR lower limit: {lower:.2f}")
    print(f"{column} IQR upper limit: {upper:.2f}")
    print(df[[column, flag_col]])

    return df


def normalize_columns(df, columns):
    """Create scaled columns while keeping original business values."""
    df = df.copy()
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[columns])

    scaled_df = pd.DataFrame(
        scaled,
        columns=[c + "_Scaled" for c in columns],
        index=df.index
    )
    return pd.concat([df, scaled_df], axis=1)


def main():
    print("WEEK 2: LOGISTICS DATA PREPROCESSING")
    print("Synthetic sample data - for demonstration only")

    raw_df = create_sample_data()
    inspect_data(raw_df)

    cleaned_df, numeric_cols = clean_data(raw_df)
    cleaned_df = flag_outliers_iqr(cleaned_df, "Shipping_Cost")
    cleaned_df = normalize_columns(cleaned_df, numeric_cols)

    output_file = "cleaned_logistics_data.csv"
    cleaned_df.to_csv(output_file, index=False)

    print("\\n--- FINAL VALIDATION ---")
    print("Final dataset shape:", cleaned_df.shape)
    print("Missing values:")
    print(cleaned_df.isnull().sum())
    scaled_cols = [c + "_Scaled" for c in numeric_cols]
    print("\\nScaled column minimums:")
    print(cleaned_df[scaled_cols].min())
    print("\\nScaled column maximums:")
    print(cleaned_df[scaled_cols].max())
    print(f"\\nSaved cleaned dataset to: {output_file}")


if __name__ == "__main__":
    main()
