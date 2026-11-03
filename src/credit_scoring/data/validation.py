"""Pandera validation suite for the credit-card-clients dataset.

The suite encodes the data contract for *incoming* data: dtypes, mandatory
columns, no nulls in key fields and expected value ranges. 'validate_dataset'
raises 'pandera.errors.SchemaError' on contract violations, which the test
suite uses to prove that anomalous data is rejected.

Usage:
    python -m credit_scoring.data.validation [CSV_PATH]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

from credit_scoring.config import (
    BILL_AMOUNT_COLUMNS,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    PROCESSED_DATA_FILE,
    TARGET_COLUMN,
)

PAY_STATUS_MIN, PAY_STATUS_MAX = -2, 9


def build_schema() -> DataFrameSchema:
    """Build the Pandera schema (suite of rules) for the cleaned dataset."""
    columns: dict[str, Column] = {
        "ID": Column(int, nullable=False),
        "LIMIT_BAL": Column(
            int, Check.in_range(0, 1_000_000), nullable=False, description="Credit limit, NT$"
        ),
        "SEX": Column(int, Check.isin([1, 2]), nullable=False),
        "EDUCATION": Column(
            int, Check.isin([1, 2, 3, 4]), nullable=False, description="1..4 after cleaning"
        ),
        "MARRIAGE": Column(int, Check.isin([1, 2, 3]), nullable=False),
        "AGE": Column(int, Check.in_range(18, 100), nullable=False),
        TARGET_COLUMN: Column(int, Check.isin([0, 1]), nullable=False),
    }
    for name in PAY_STATUS_COLUMNS:
        columns[name] = Column(int, Check.in_range(PAY_STATUS_MIN, PAY_STATUS_MAX), nullable=False)
    for name in BILL_AMOUNT_COLUMNS:
        columns[name] = Column(int, nullable=False)  # negative balances are legitimate
    for name in PAY_AMOUNT_COLUMNS:
        columns[name] = Column(int, Check.greater_than_or_equal_to(0), nullable=False)
    return DataFrameSchema(columns=columns, strict=True, coerce=False)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate *df* against the schema; raise SchemaError on violations."""
    return build_schema().validate(df, lazy=True)


def validate_file(csv_path: Path | str = PROCESSED_DATA_FILE) -> bool:
    """Load a CSV file and validate it. Returns True when valid."""
    df = pd.read_csv(csv_path)
    validate_dataset(df)
    print(f"Validation PASSED for {csv_path} ({df.shape[0]} rows, {df.shape[1]} columns)")
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", default=str(PROCESSED_DATA_FILE))
    args = parser.parse_args(argv)
    validate_file(args.csv_path)


if __name__ == "__main__":
    sys.exit(main())
