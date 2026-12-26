
import joblib

from pathlib import Path


def save_model(trained_model, model_path="models/aura_sales_model.joblib"):

    if not isinstance(trained_model, dict):
        raise TypeError("Trained model must be a dictionary.")

    required_keys = [
        "model",
        "scaler",
        "feature_names"
    ]

    for key in required_keys:
        if key not in trained_model:
            raise ValueError(f"Missing required key: {key}")

    model_path = Path(model_path)

    if model_path.suffix.lower() != ".joblib":
        raise ValueError("Model file must have a .joblib extension.")

    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(trained_model, model_path)

    return model_path


def load_model(model_path="models/aura_sales_model.joblib"):

    model_path = Path(model_path)

    if model_path.suffix.lower() != ".joblib":
        raise ValueError("Model file must have a .joblib extension.")

    if not model_path.exists():
        raise FileNotFoundError("Saved model does not exist.")

    trained_model = joblib.load(model_path)

    if not isinstance(trained_model, dict):
        raise ValueError("Invalid saved model format.")

    required_keys = [
        "model",
        "scaler",
        "feature_names"
    ]

    for key in required_keys:
        if key not in trained_model:
            raise ValueError(f"Saved model is missing: {key}")

    return trained_model
