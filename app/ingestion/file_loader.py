import pandas as pd
from pathlib import Path


def load_file(file_path):

    file_path = Path(file_path)

    if file_path.suffix.lower() not in [".csv", ".xlsx", ".xls"]:
        raise ValueError("Unsupported file format.")

    if not file_path.exists():
        raise FileNotFoundError("File does not exist.")

    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)

    return pd.read_excel(file_path)