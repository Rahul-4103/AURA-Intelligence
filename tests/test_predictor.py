
import pytest
import pandas as pd

from app.ml_engine.preprocessing import prepare_data
from app.ml_engine.trainer import train_model
from app.ml_engine.predictor import predict_sales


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


def test_valid_prediction(trained_model):

    new_data = pd.DataFrame({
        "advertising_spend": [11000, 12000]
    })

    predictions = predict_sales(
        trained_model,
        new_data
    )

    assert len(predictions) == 2
    assert predictions[0] == pytest.approx(35000)
    assert predictions[1] == pytest.approx(38000)


def test_invalid_model():

    with pytest.raises(TypeError):
        predict_sales(
            [],
            pd.DataFrame({"advertising_spend": [11000]})
        )


def test_invalid_input_data(trained_model):

    with pytest.raises(TypeError):
        predict_sales(trained_model, [11000])


def test_empty_prediction_data(trained_model):

    new_data = pd.DataFrame(
        columns=["advertising_spend"]
    )

    with pytest.raises(ValueError):
        predict_sales(trained_model, new_data)


def test_incorrect_features(trained_model):

    new_data = pd.DataFrame({
        "marketing_budget": [11000]
    })

    with pytest.raises(ValueError):
        predict_sales(trained_model, new_data)


def test_missing_prediction_values(trained_model):

    new_data = pd.DataFrame({
        "advertising_spend": [None]
    })

    with pytest.raises(ValueError):
        predict_sales(trained_model, new_data)


def test_non_numeric_prediction_data(trained_model):

    new_data = pd.DataFrame({
        "advertising_spend": ["high"]
    })

    with pytest.raises(ValueError):
        predict_sales(trained_model, new_data)
