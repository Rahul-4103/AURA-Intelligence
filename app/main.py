
import argparse
import json

from pathlib import Path

from app.ingestion.file_loader import load_file
from app.profiling.profiler import profile_data
from app.validation.validator import validate_data
from app.utils.helpers import save_json_report


def run_analysis(file_path, required_columns=None):

    data = load_file(file_path)

    validation_result = validate_data(
        data,
        required_columns=required_columns
    )

    profile_result = profile_data(data)

    report = {
        "file_name": Path(file_path).name,
        "validation": validation_result,
        "profile": profile_result
    }

    report_path = save_json_report(report)

    return {
        "report": report,
        "report_path": str(report_path)
    }


def main():

    parser = argparse.ArgumentParser(
        description="AURA AI Intelligence Platform"
    )

    parser.add_argument(
        "file_path",
        help="Path to the CSV or Excel dataset"
    )

    parser.add_argument(
        "--required-columns",
        nargs="*",
        default=None,
        help="Required column names for validation"
    )

    args = parser.parse_args()

    try:

        result = run_analysis(
            args.file_path,
            required_columns=args.required_columns
        )

        print("\nAURA DATA INTELLIGENCE REPORT")
        print("=" * 40)

        print(json.dumps(
            result["report"],
            indent=4,
            ensure_ascii=False
        ))

        print("\nReport saved successfully:")
        print(result["report_path"])

    except (FileNotFoundError, ValueError, TypeError) as error:

        print(f"\nAURA ERROR: {error}")


if __name__ == "__main__":
    main()
