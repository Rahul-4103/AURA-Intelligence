
import pytest
import pandas as pd

from app.ml_engine.preprocessing import prepare_data
from app.ml_engine.trainer import train_model
from app.ml_engine.evaluator import evaluate_model


@pytest.fixture
def model_and_data():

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

    model = train_model(prepared)

    return model, prepared


def test_valid_model_evaluation(model_and_data):

    model, prepared = model_and_data

    result = evaluate_model(model, prepared)

    assert "mae" in result
    assert "mse" in result
    assert "rmse" in result
    assert "r2_score" in result


def test_perfect_model_metrics(model_and_data):

    model, prepared = model_and_data

    result = evaluate_model(model, prepared)

    assert result["mae"] == pytest.approx(0, abs=1e-9)
    assert result["mse"] == pytest.approx(0, abs=1e-9)
    assert result["rmse"] == pytest.approx(0, abs=1e-9)
    assert result["r2_score"] == pytest.approx(1, abs=1e-9)


def test_invalid_model_input():

    with pytest.raises(TypeError):
        evaluate_model([], {})


def test_missing_model():

    with pytest.raises(ValueError):
        evaluate_model({}, {
            "X_test": [[1]],
            "y_test": [5000]
        })


def test_missing_testing_data(model_and_data):

    model, prepared = model_and_data

    with pytest.raises(ValueError):
        evaluate_model(model, {
            "X_train": prepared["X_train"],
            "y_train": prepared["y_train"]
        })


def test_empty_testing_data(model_and_data):

    model, prepared = model_and_data

    with pytest.raises(ValueError):
        evaluate_model(model, {
            "X_test": [],
            "y_test": []
        })
