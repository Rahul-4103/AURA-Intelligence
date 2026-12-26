
import pytest
import pandas as pd

from app.ml_engine.preprocessing import prepare_data
from app.ml_engine.trainer import train_model
from app.ml_engine.model_manager import save_model, load_model


@pytest.fixture
def trained_model():

    data = pd.DataFrame({
        "advertising_spend": [
            1000, 2000, 3000, 4000, 5000,
            6000, 7000, 8000, 9000, 10000
        ],
        "sales": [
            5000, 8000, 11000, 14000, 17000,
            20000, 23000, 26000, 29000, 32000
        ]
    })

    prepared = prepare_data(
        data,
        target_column="sales"
    )

    return train_model(prepared)


def test_save_model(trained_model, tmp_path):

    model_path = tmp_path / "sales_model.joblib"

    result = save_model(
        trained_model,
        model_path
    )

    assert result.exists()


def test_load_model(trained_model, tmp_path):

    model_path = tmp_path / "sales_model.joblib"

    save_model(trained_model, model_path)

    loaded_model = load_model(model_path)

    assert "model" in loaded_model
    assert "scaler" in loaded_model
    assert "feature_names" in loaded_model


def test_save_and_load_predictions(trained_model, tmp_path):

    import numpy as np

    model_path = tmp_path / "sales_model.joblib"

    save_model(trained_model, model_path)

    loaded_model = load_model(model_path)

    new_data = pd.DataFrame({
        "advertising_spend": [11000, 12000]
    })

    original_predictions = trained_model["model"].predict(
        trained_model["scaler"].transform(new_data)
    )

    loaded_predictions = loaded_model["model"].predict(
        loaded_model["scaler"].transform(new_data)
    )

    assert np.allclose(
        original_predictions,
        loaded_predictions
    )


def test_invalid_model():

    with pytest.raises(TypeError):
        save_model([], "models/test.joblib")


def test_missing_model_key():

    with pytest.raises(ValueError):
        save_model(
            {"model": None},
            "models/test.joblib"
        )


def test_missing_saved_model(tmp_path):

    model_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(model_path)


def test_invalid_file_extension(trained_model, tmp_path):

    model_path = tmp_path / "sales_model.pkl"

    with pytest.raises(ValueError):
        save_model(trained_model, model_path)
