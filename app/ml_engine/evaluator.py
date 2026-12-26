
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(trained_model, prepared_data):

    if not isinstance(trained_model, dict):
        raise TypeError("Trained model must be a dictionary.")

    if not isinstance(prepared_data, dict):
        raise TypeError("Prepared data must be a dictionary.")

    if "model" not in trained_model:
        raise ValueError("Trained model is missing.")

    if "X_test" not in prepared_data or "y_test" not in prepared_data:
        raise ValueError("Testing data is missing.")

    X_test = prepared_data["X_test"]
    y_test = prepared_data["y_test"]

    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("Testing data cannot be empty.")

    predictions = trained_model["model"].predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2_score": float(r2)
    }
