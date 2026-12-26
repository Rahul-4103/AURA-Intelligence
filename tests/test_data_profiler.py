
import pytest
import pandas as pd

from app.ingestion.file_loader import load_file
from app.profiling.profiler import profile_data


def test_profile_data():

    data = load_file("sample_data/sales.csv")

    result = profile_data(data)

    assert result["dataset_overview"]["total_rows"] == 5
    assert result["dataset_overview"]["total_columns"] == 4
    assert result["dataset_overview"]["duplicate_rows"] == 0


def test_missing_value_detection():

    data = pd.DataFrame({
        "name": ["Rahul", "Amit", None],
        "sales": [1000, 2000, 3000]
    })

    result = profile_data(data)

    assert result["column_profiles"]["name"]["missing_values"] == 1


def test_invalid_input():

    with pytest.raises(TypeError):
        profile_data([100, 200, 300])
