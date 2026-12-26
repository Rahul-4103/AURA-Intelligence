
import pytest
import pandas as pd

from app.validation.validator import validate_data


def test_valid_dataset():

    data = pd.DataFrame({
        "order_id": [101, 102, 103],
        "product": ["Laptop", "Mouse", "Keyboard"],
        "sales": [50000, 1500, 3000]
    })

    result = validate_data(
        data,
        required_columns=["order_id", "product", "sales"]
    )

    assert result["is_valid"] is True
    assert len(result["issues"]) == 0


def test_missing_required_columns():

    data = pd.DataFrame({
        "order_id": [101, 102],
        "product": ["Laptop", "Mouse"]
    })

    result = validate_data(
        data,
        required_columns=["order_id", "product", "sales"]
    )

    assert result["is_valid"] is False
    assert len(result["issues"]) == 1


def test_duplicate_records():

    data = pd.DataFrame({
        "order_id": [101, 101],
        "sales": [50000, 50000]
    })

    result = validate_data(data)

    assert len(result["warnings"]) > 0


def test_invalid_input():

    with pytest.raises(TypeError):
        validate_data([100, 200, 300])
