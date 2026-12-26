
import pandas as pd


def validate_data(data, required_columns=None):

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    issues = []
    warnings = []

    if data.empty:
        issues.append("Dataset is empty.")

    if data.columns.duplicated().any():
        issues.append("Dataset contains duplicate column names.")

    if required_columns:

        missing_columns = [
            column for column in required_columns
            if column not in data.columns
        ]

        if missing_columns:
            issues.append(
                f"Missing required columns: {missing_columns}"
            )

    if data.isna().all(axis=1).any():
        warnings.append("Dataset contains completely empty rows.")

    if data.duplicated().any():
        warnings.append("Dataset contains duplicate records.")

    for column in data.columns:

        if data[column].isna().any():

            warnings.append(
                f"Column '{column}' contains missing values."
            )

    result = {
        "is_valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings
    }

    return result
