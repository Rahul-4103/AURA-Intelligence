
import pandas as pd


def predict_sales(trained_model, new_data):

    if not isinstance(trained_model, dict):
        raise TypeError("Trained model must be a dictionary.")

    if not isinstance(new_data, pd.DataFrame):
        raise TypeError("Input data must be a Pandas DataFrame.")

    required_keys = [
        "model",
        "scaler",
        "feature_names"
    ]

    for key in required_keys:
        if key not in trained_model:
            raise ValueError(f"Missing trained model key: {key}")

    if new_data.empty:
        raise ValueError("Prediction data cannot be empty.")

    feature_names = trained_model["feature_names"]

    if list(new_data.columns) != feature_names:
        raise ValueError("Input features do not match training features.")

    if new_data.isna().any().any():
        raise ValueError("Prediction data contains missing values.")

    if not all(pd.api.types.is_numeric_dtype(new_data[col]) for col in new_data.columns):
        raise ValueError("All prediction features must be numerical.")

    scaled_data = trained_model["scaler"].transform(new_data)

    predictions = trained_model["model"].predict(scaled_data)

    return predictions.tolist()
