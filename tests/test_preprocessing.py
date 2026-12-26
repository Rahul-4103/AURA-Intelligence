
import pytest
import pandas as pd

from app.ml_engine.preprocessing import prepare_data


@pytest.fixture
def sample_data():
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


def test_prepare_valid_data(sample_data):

    result = prepare_data(
        sample_data,
        target_column="sales"
    )

    assert len(result["X_train"]) == 8
    assert len(result["X_test"]) == 2

    assert len(result["y_train"]) == 8
    assert len(result["y_test"]) == 2

    assert result["feature_names"] == ["advertising_spend"]


def test_invalid_input_type():

    with pytest.raises(TypeError):
        prepare_data(
            [1000, 2000, 3000],
            target_column="sales"
        )


def test_empty_dataset():

    data = pd.DataFrame()

    with pytest.raises(ValueError):
        prepare_data(data, target_column="sales")


def test_missing_target_column(sample_data):

    with pytest.raises(ValueError):
        prepare_data(
            sample_data,
            target_column="profit"
        )


def test_missing_values_in_target():

    data = pd.DataFrame({
        "advertising_spend": [1000, 2000, 3000],
        "sales": [5000, None, 11000]
    })

    with pytest.raises(ValueError):
        prepare_data(data, target_column="sales")


def test_missing_values_in_features():

    data = pd.DataFrame({
        "advertising_spend": [1000, None, 3000],
        "sales": [5000, 8000, 11000]
    })

    with pytest.raises(ValueError):
        prepare_data(data, target_column="sales")


def test_non_numeric_features():

    data = pd.DataFrame({
        "advertising_spend": ["low", "medium", "high"],
        "sales": [5000, 8000, 11000]
    })

    with pytest.raises(ValueError):
        prepare_data(data, target_column="sales")


def test_non_numeric_target():

    data = pd.DataFrame({
        "advertising_spend": [1000, 2000, 3000],
        "sales": ["low", "medium", "high"]
    })

    with pytest.raises(ValueError):
        prepare_data(data, target_column="sales")


def test_invalid_test_size(sample_data):

    with pytest.raises(ValueError):
        prepare_data(
            sample_data,
            target_column="sales",
            test_size=1.5
        )
