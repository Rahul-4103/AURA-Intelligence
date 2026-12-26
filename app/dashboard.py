
import json
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ingestion.file_loader import load_file
from app.profiling.profiler import profile_data
from app.validation.validator import validate_data
from app.utils.helpers import sanitize_data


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
            """
        )

        return

    try:

        suffix = Path(uploaded_file.name).suffix.lower()

        if suffix not in [".csv", ".xlsx", ".xls"]:
            st.error("Unsupported file format.")
            return

        st.sidebar.success("Dataset uploaded successfully.")

        data = None

        with st.spinner("Analysing your business dataset..."):

            data, validation, profile, report = process_dataset(
                uploaded_file
            )

        st.success("Dataset analysis completed.")

        tab1, tab2, tab3, tab4 = st.tabs([
            "Overview",
            "Data Quality",
            "Statistics",
            "Validation"
        ])

        with tab1:
            display_overview(data, profile)

        with tab2:
            display_data_quality(profile)

        with tab3:
            display_statistics(profile)

        with tab4:
            display_validation(validation)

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
