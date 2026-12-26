import pytest
import pandas as pd
from app.ingestion.file_loader import load_file


def test_load_csv():
    data = load_file("sample_data/sales.csv")

    assert isinstance(data, pd.DataFrame)
    assert len(data) == 5


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_file("sample_data/missing.csv")


def test_unsupported_format():
    with pytest.raises(ValueError):
        load_file("sample_data/document.txt")