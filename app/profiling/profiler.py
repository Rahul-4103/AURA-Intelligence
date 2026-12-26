
import pandas as pd
import numpy as np


def profile_data(data):

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    column_profiles = {}

    for column in data.columns:

        column_data = data[column]

        missing_values = int(column_data.isna().sum())

        missing_percentage = (
            round(float(column_data.isna().mean() * 100), 2)
            if len(data) > 0 else 0.0
        )

        unique_values = int(column_data.nunique())

        column_profile = {
            "data_type": str(column_data.dtype),
            "missing_values": missing_values,
            "missing_percentage": missing_percentage,
            "unique_values": unique_values
        }

        if pd.api.types.is_numeric_dtype(column_data):

            numeric_data = column_data.dropna()

            if len(numeric_data) > 0:

                Q1 = float(numeric_data.quantile(0.25))
                Q3 = float(numeric_data.quantile(0.75))

                IQR = Q3 - Q1

                lower_bound = Q1 - (1.5 * IQR)
                upper_bound = Q3 + (1.5 * IQR)

                outliers = numeric_data[
                    (numeric_data < lower_bound) |
                    (numeric_data > upper_bound)
                ]

                column_profile["statistics"] = {
                    "mean": float(numeric_data.mean()),
                    "median": float(numeric_data.median()),
                    "standard_deviation": float(numeric_data.std()),
                    "minimum": float(numeric_data.min()),
                    "maximum": float(numeric_data.max())
                }

                column_profile["outliers"] = {
                    "count": int(len(outliers)),
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound)
                }

            else:

                column_profile["statistics"] = None
                column_profile["outliers"] = None

        else:

            column_profile["statistics"] = None
            column_profile["outliers"] = None

        column_profiles[column] = column_profile

    profile = {
        "dataset_overview": {
            "total_rows": int(data.shape[0]),
            "total_columns": int(data.shape[1]),
            "duplicate_rows": int(data.duplicated().sum())
        },

        "column_profiles": column_profiles
    }

    return profile
