
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_data(
    data,
    target_column,
    test_size=0.2,
    random_state=42
):

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if data.empty:
        raise ValueError("Dataset cannot be empty.")

    if target_column not in data.columns:
        raise ValueError("Target column does not exist.")

    if data[target_column].isna().any():
        raise ValueError("Target column contains missing values.")

    X = data.drop(columns=[target_column])
    y = data[target_column]

    if X.empty or X.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature.")

    if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
        raise ValueError("All features must be numerical.")

    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Target column must be numerical for regression.")

    if X.isna().any().any():
        raise ValueError("Features contain missing values.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": list(X.columns)
    }
