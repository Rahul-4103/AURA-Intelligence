
import pytest
import pandas as pd

from app.ml_engine.preprocessing import prepare_data
from app.ml_engine.trainer import train_model


@pytest.fixture
def prepared_data():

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

    return prepare_data(
        data,
        target_column="sales"
    )


def test_train_valid_model(prepared_data):

    result = train_model(prepared_data)

    assert "model" in result
    assert "scaler" in result
    assert "feature_names" in result

    assert result["feature_names"] == ["advertising_spend"]


def test_model_coefficients(prepared_data):

    result = train_model(prepared_data)

    assert len(result["coefficients"]) == 1

    assert isinstance(result["intercept"], float)


def test_invalid_input():

    with pytest.raises(TypeError):
        train_model([1000, 2000, 3000])


def test_missing_training_key():

    with pytest.raises(ValueError):
        train_model({
            "X_train": [[1], [2]],
            "y_train": [5000, 8000]
        })


def test_empty_training_data():

    prepared = {
        "X_train": [],
        "y_train": [],
        "scaler": None,
        "feature_names": ["advertising_spend"]
    }

    with pytest.raises(ValueError):
        train_model(prepared)


def test_mismatched_training_data():

    prepared = {
        "X_train": [[1], [2], [3]],
        "y_train": [5000, 8000],
        "scaler": None,
        "feature_names": ["advertising_spend"]
    }

    with pytest.raises(ValueError):
        train_model(prepared)
