
import pytest
import pandas as pd

from app.ml_engine.pipeline import (
    train_and_evaluate,
    generate_predictions
)


@pytest.fixture
def sales_data():

    return pd.DataFrame({
        "advertising_spend": [
            1000, 2000, 3000, 4000, 5000,
            6000, 7000, 8000, 9000, 10000
        ],
        "sales": [
            5000, 8000, 11000, 14000, 17000,
            20000, 23000, 26000, 29000, 32000
        ]
    })


def test_complete_training_pipeline(sales_data):

    result = train_and_evaluate(
        sales_data,
        target_column="sales"
    )

    assert "trained_model" in result
    assert "prepared_data" in result
    assert "evaluation" in result


def test_pipeline_evaluation(sales_data):

    result = train_and_evaluate(
        sales_data,
        target_column="sales"
    )

    evaluation = result["evaluation"]

    assert evaluation["mae"] < 1e-9
    assert evaluation["r2_score"] == pytest.approx(1)


def test_pipeline_predictions(sales_data):

    result = train_and_evaluate(
        sales_data,
        target_column="sales"
    )

    new_data = pd.DataFrame({
        "advertising_spend": [11000, 12000, 15000]
    })

    predictions = generate_predictions(
        result["trained_model"],
        new_data
    )

    assert predictions == pytest.approx([
        35000, 38000, 47000
    ])


def test_invalid_target(sales_data):

    with pytest.raises(ValueError):
        train_and_evaluate(
            sales_data,
            target_column="profit"
        )
