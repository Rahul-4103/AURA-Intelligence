
from sklearn.linear_model import LinearRegression


def train_model(prepared_data):

    required_keys = [
        "X_train",
        "y_train",
        "scaler",
        "feature_names"
    ]

    if not isinstance(prepared_data, dict):
        raise TypeError("Prepared data must be a dictionary.")

    for key in required_keys:
        if key not in prepared_data:
            raise ValueError(f"Missing required key: {key}")

    X_train = prepared_data["X_train"]
    y_train = prepared_data["y_train"]

    if len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("Training data cannot be empty.")

    if len(X_train) != len(y_train):
        raise ValueError("Features and target have different lengths.")

    model = LinearRegression()

    model.fit(X_train, y_train)

    return {
        "model": model,
        "scaler": prepared_data["scaler"],
        "feature_names": prepared_data["feature_names"],
        "coefficients": model.coef_.tolist(),
        "intercept": float(model.intercept_)
    }
