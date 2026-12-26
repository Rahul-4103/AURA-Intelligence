# AURA Intelligence

**AI-powered Business Intelligence Platform**

AURA Intelligence is a Python-based business intelligence application that helps users upload business datasets, analyse data quality, explore statistical summaries, and build regression models to generate predictions.

## Features

### 1. Data Ingestion
- Upload CSV and Excel datasets.
- Read and process datasets using Pandas.

### 2. Data Profiling
- Dataset dimensions and structure.
- Missing-value analysis.
- Duplicate-record detection.
- Unique-value counts and data types.
- Numerical statistics.
- Potential numerical outlier detection using the IQR method.

### 3. Data Validation
- Empty dataset checks.
- Duplicate column detection.
- Required-column validation.
- Missing-value and duplicate-record warnings.

### 4. Machine Learning
- Numerical regression using Scikit-learn.
- Feature scaling using StandardScaler.
- Training and testing data split.
- Linear Regression model training.
- Model evaluation using MAE, MSE, RMSE and R².
- Feature coefficient inspection.
- New predictions through manual input.

### 5. Interactive Dashboard
- Streamlit-based interface.
- Interactive Plotly visualisations.
- Dataset preview and analysis.
- Downloadable JSON intelligence reports.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| Visualisation | Plotly |
| Excel Support | OpenPyXL |
| Model Persistence | Joblib |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Project Structure

```text
AURA_Intelligence/
│
├── app/
│   ├── ingestion/
│   ├── profiling/
│   ├── validation/
│   ├── utils/
│   ├── ml_engine/
│   ├── main.py
│   └── dashboard.py
│
├── tests/
├── sample_data/
├── reports/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Rahul-4103/AURA-Intelligence.git
cd AURA-Intelligence
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Application

Launch the Streamlit dashboard:

```bash
python -m streamlit run app/dashboard.py
```

Upload a CSV or Excel dataset to begin analysing it.

## Sample Machine Learning Dataset

A sample training dataset is available at:

`sample_data/sales_training.csv`

It demonstrates a numerical sales prediction workflow using advertising expenditure as the input feature.

The sample data follows a predefined mathematical relationship. Its excellent evaluation results are intended for demonstrating the ML workflow and should not be interpreted as real-world predictive performance.

## Current ML Limitations

- The current regression pipeline requires numerical features.
- The target column must be numerical.
- Missing values in the selected target and feature columns must be handled before training.
- Classification and categorical feature encoding are not currently implemented.
- Model evaluation uses a held-out test split and does not establish real-world generalisation.

## Testing

Run the complete test suite:

```bash
python -m pytest -v
```

The current project test suite contains **53 passing tests**.

## Project Status

AURA currently includes data ingestion, profiling, validation, an interactive dashboard, and a numerical regression workflow.

Further development is planned for advanced analytics, natural-language business intelligence, and additional AI capabilities.

---

**Repository:** https://github.com/Rahul-4103/AURA-Intelligence