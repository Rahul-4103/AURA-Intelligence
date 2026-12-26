
import json
import math
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime


def sanitize_data(data):

    if isinstance(data, dict):
        return {
            str(key): sanitize_data(value)
            for key, value in data.items()
        }

    if isinstance(data, (list, tuple)):
        return [sanitize_data(value) for value in data]

    if isinstance(data, np.generic):
        return sanitize_data(data.item())

    if isinstance(data, float) and not math.isfinite(data):
        return None

    if isinstance(data, (pd.Timestamp, datetime)):
        return data.isoformat()

    if isinstance(data, Path):
        return str(data)

    return data


def generate_report_filename(prefix="aura_report"):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return f"{prefix}_{timestamp}.json"


def save_json_report(report, output_dir="reports", filename=None):

    if not isinstance(report, dict):
        raise TypeError("Report must be a dictionary.")

    output_path = Path(output_dir)

    output_path.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = generate_report_filename()

    if Path(filename).name != filename or Path(filename).suffix.lower() != ".json":
        raise ValueError("Filename must be a simple JSON filename.")

    file_path = output_path / filename

    clean_report = sanitize_data(report)

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(
            clean_report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    return file_path
