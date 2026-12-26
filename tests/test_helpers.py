
import json
import pytest
import numpy as np

from pathlib import Path
from app.utils.helpers import (
    sanitize_data,
    generate_report_filename,
    save_json_report
)


def test_sanitize_data():

    data = {
        "sales": np.int64(5000),
        "profit": float("nan")
    }

    result = sanitize_data(data)

    assert result["sales"] == 5000
    assert result["profit"] is None


def test_generate_report_filename():

    filename = generate_report_filename()

    assert filename.startswith("aura_report_")
    assert filename.endswith(".json")


def test_save_json_report(tmp_path):

    report = {
        "total_sales": 5000,
        "total_orders": 10
    }

    file_path = save_json_report(
        report,
        output_dir=tmp_path
    )

    assert file_path.exists()

    with open(file_path, "r", encoding="utf-8") as file:
        result = json.load(file)

    assert result["total_sales"] == 5000


def test_invalid_report():

    with pytest.raises(TypeError):
        save_json_report([100, 200, 300])
