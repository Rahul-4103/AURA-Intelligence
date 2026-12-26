import hashlib
import json
import tempfile
import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ingestion.file_loader import load_file
from app.profiling.profiler import profile_data
from app.validation.validator import validate_data
from app.utils.helpers import sanitize_data
from app.ml_engine.pipeline import train_and_evaluate, generate_predictions


st.set_page_config(
    page_title="AURA Intelligence",
    page_icon="📊",
    layout="wide"
)


def process_dataset(uploaded_file, required_columns=None):

    suffix = Path(uploaded_file.name).suffix.lower()

    with tempfile.TemporaryDirectory() as temp_dir:

        file_path = Path(temp_dir) / f"uploaded_file{suffix}"

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getvalue())

        data = load_file(file_path)

    validation = validate_data(
        data,
        required_columns=required_columns
    )

    profile = profile_data(data)

    report = {
        "file_name": uploaded_file.name,
        "validation": validation,
        "profile": profile
    }

    return data, validation, profile, report


def display_overview(data, profile):

    overview = profile["dataset_overview"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", overview["total_rows"])
    col2.metric("Total Columns", overview["total_columns"])
    col3.metric("Duplicate Rows", overview["duplicate_rows"])

    missing_values = sum(
        column["missing_values"]
        for column in profile["column_profiles"].values()
    )

    col4.metric("Missing Values", missing_values)

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(100),
        use_container_width=True
    )


def display_data_quality(profile):

    st.subheader("Data Quality Analysis")

    column_data = profile["column_profiles"]

    quality_data = pd.DataFrame([
        {
            "Column": column,
            "Data Type": details["data_type"],
            "Missing Values": details["missing_values"],
            "Missing Percentage": details["missing_percentage"],
            "Unique Values": details["unique_values"]
        }
        for column, details in column_data.items()
    ])

    st.dataframe(
        quality_data,
        use_container_width=True,
        hide_index=True
    )

    missing_data = quality_data[
        quality_data["Missing Values"] > 0
    ]

    if not missing_data.empty:

        figure = px.bar(
            missing_data,
            x="Column",
            y="Missing Values",
            title="Missing Values by Column"
        )

        st.plotly_chart(
            figure,
            use_container_width=True
        )

    else:
        st.success("No missing values detected.")


def display_statistics(profile):

    st.subheader("Statistical Analysis")

    statistics = []

    for column, details in profile["column_profiles"].items():

        if details["statistics"] is not None:

            row = {
                "Column": column,
                **details["statistics"]
            }

            statistics.append(row)

    if statistics:

        statistics_df = pd.DataFrame(statistics)

        st.dataframe(
            statistics_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No numerical columns available for statistical analysis.")


def display_validation(validation):

    st.subheader("Validation Results")

    if validation["is_valid"]:
        st.success("Dataset passed required validation checks.")
    else:
        st.error("Dataset has validation issues.")

    if validation["issues"]:

        st.markdown("**Issues**")

        for issue in validation["issues"]:
            st.error(issue)

    if validation["warnings"]:

        st.markdown("**Warnings**")

        for warning in validation["warnings"]:
            st.warning(warning)

    if not validation["issues"] and not validation["warnings"]:
        st.success("No validation issues or warnings found.")


def display_ml_analysis(data, dataset_id):

    st.subheader("Machine Learning Analysis")

    st.write(
        "Train a regression model using your uploaded business dataset "
        "and generate predictions."
    )

    numeric_columns = [
        column
        for column in data.columns
        if pd.api.types.is_numeric_dtype(data[column])
    ]

    if len(numeric_columns) < 2:
        st.warning(
            "At least two numerical columns are required: "
            "one target and one feature."
        )
        return

    target_column = st.selectbox(
        "Select Target Column",
        options=numeric_columns,
        help="Choose the numerical column you want the model to predict."
    )

    feature_columns = [
        column
        for column in data.columns
        if column != target_column
    ]

    non_numeric_features = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(data[column])
    ]

    if non_numeric_features:
        st.warning(
            "The current ML pipeline requires every feature to be numerical. "
            f"These columns are not supported yet: {non_numeric_features}"
        )
        return

    if data[target_column].isna().any():
        st.warning(
            "The selected target column contains missing values. "
            "Clean the target column before training."
        )
        return

    if data[feature_columns].isna().any().any():
        st.warning(
            "Feature columns contain missing values. "
            "Clean the dataset before training."
        )
        return

    if len(data) < 10:
        st.warning(
            "Please upload at least 10 records for this demo model."
        )
        return

    st.caption(
        f"Target: {target_column} | "
        f"Features: {len(feature_columns)} | "
        f"Records: {len(data)}"
    )

    if st.button(
        "Train Regression Model",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Training regression model..."):

                result = train_and_evaluate(
                    data=data,
                    target_column=target_column,
                    test_size=0.2,
                    random_state=42
                )

            st.session_state["aura_ml_result"] = result
            st.session_state["aura_ml_dataset_id"] = dataset_id
            st.session_state["aura_ml_target"] = target_column

            st.success("Model training completed successfully.")

        except Exception as error:
            st.error(f"Model training failed: {error}")
            return

    trained_result = st.session_state.get("aura_ml_result")

    saved_dataset_id = st.session_state.get("aura_ml_dataset_id")
    saved_target = st.session_state.get("aura_ml_target")

    if (
        trained_result is None
        or saved_dataset_id != dataset_id
        or saved_target != target_column
    ):
        st.info("Train the model to view performance and generate predictions.")
        return

    evaluation = trained_result["evaluation"]

    st.divider()
    st.subheader("Model Performance")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "MAE",
        f"{evaluation['mae']:.4f}"
    )

    metric2.metric(
        "MSE",
        f"{evaluation['mse']:.4f}"
    )

    metric3.metric(
        "RMSE",
        f"{evaluation['rmse']:.4f}"
    )

    metric4.metric(
        "R² Score",
        f"{evaluation['r2_score']:.4f}"
    )

    st.caption(
        "Metrics are calculated on the held-out test dataset. "
        "A higher R² generally indicates a better fit; lower error "
        "metrics generally indicate better predictions."
    )

    st.divider()
    st.subheader("Feature Coefficients")

    coefficients = trained_result["trained_model"]["coefficients"]

    coefficient_data = pd.DataFrame({
        "Feature": feature_columns,
        "Coefficient": coefficients
    })

    st.dataframe(
        coefficient_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.subheader("Generate New Predictions")

    st.write(
        "Enter values for each feature to estimate the target value."
    )

    trained_model = trained_result["trained_model"]

    with st.form("aura_prediction_form"):

        input_values = {}

        for feature in trained_model["feature_names"]:

            default_value = float(data[feature].median())

            input_values[feature] = st.number_input(
                f"{feature}",
                value=default_value,
                key=f"prediction_{feature}"
            )

        predict_button = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if predict_button:

        try:

            prediction_data = pd.DataFrame(
                [input_values],
                columns=trained_model["feature_names"]
            )

            predictions = generate_predictions(
                trained_model=trained_model,
                new_data=prediction_data
            )

            st.success(
                f"Predicted {target_column}: "
                f"{predictions[0]:,.2f}"
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


def main():

    st.title("AURA Intelligence")
    st.caption("AI-powered Business Intelligence Platform")

    st.sidebar.title("Data Workspace")

    uploaded_file = st.sidebar.file_uploader(
        "Upload Business Dataset",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is None:

        st.info("Upload a CSV or Excel dataset to begin analysis.")

        st.markdown(
            """
            ### What AURA can analyse

            - Dataset structure and dimensions
            - Missing values and duplicates
            - Data types and unique values
            - Statistical summaries
            - Potential numerical outliers
            - Data validation issues
            - Numerical regression and predictions
            """
        )

        return

    try:

        suffix = Path(uploaded_file.name).suffix.lower()

        if suffix not in [".csv", ".xlsx", ".xls"]:
            st.error("Unsupported file format.")
            return

        st.sidebar.success("Dataset uploaded successfully.")

        dataset_id = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        if st.session_state.get("aura_ml_dataset_id") != dataset_id:
            st.session_state["aura_ml_result"] = None
            st.session_state["aura_ml_dataset_id"] = dataset_id
            st.session_state["aura_ml_target"] = None

        with st.spinner("Analysing your business dataset..."):

            data, validation, profile, report = process_dataset(
                uploaded_file
            )

        st.success("Dataset analysis completed.")

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Overview",
            "Data Quality",
            "Statistics",
            "Validation",
            "ML Prediction"
        ])

        with tab1:
            display_overview(data, profile)

        with tab2:
            display_data_quality(profile)

        with tab3:
            display_statistics(profile)

        with tab4:
            display_validation(validation)

        with tab5:
            display_ml_analysis(data, dataset_id)

        st.divider()

        st.subheader("Export Intelligence Report")

        clean_report = sanitize_data(report)

        json_report = json.dumps(
            clean_report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

        st.download_button(
            label="Download JSON Report",
            data=json_report,
            file_name="aura_intelligence_report.json",
            mime="application/json"
        )

    except Exception as error:

        st.error(f"Unable to process dataset: {error}")


if __name__ == "__main__":
    main()
