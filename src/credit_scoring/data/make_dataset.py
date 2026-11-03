"""Load the raw UCI .xls file and produce a cleaned dataset.

Cleaning steps:
  * skip the first Excel row, which is a grouped title (header=1);
  * normalise column names ('default payment next month' -> 'default');
  * drop exact duplicate rows (ignoring the client ID);
  * cast numeric columns to proper dtypes;
  * merge rare/undocumented category codes:
    EDUCATION {0, 5, 6} -> 4 ('others'), MARRIAGE 0 -> 3 ('others').

Usage:
    python -m credit_scoring.data.make_dataset [RAW_PATH] [OUTPUT_PATH]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from credit_scoring.config import (
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    TARGET_COLUMN,
)

RENAME_MAP = {"default payment next month": TARGET_COLUMN}

# Undocumented/rare category codes merged into the "others" bucket.
EDUCATION_OTHER = {0, 5, 6}
MARRIAGE_OTHER = {0}


def load_raw_data(raw_path: Path | str = RAW_DATA_FILE) -> pd.DataFrame:
    """Read the original Excel file (the real header is the second row)."""
    return pd.read_excel(raw_path, header=1, engine="calamine")


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw dataframe."""
    df = df.rename(columns=RENAME_MAP).copy()
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "ID"]).reset_index(drop=True)

    numeric_columns = [c for c in df.columns if c != "ID"]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="raise")

    df["EDUCATION"] = df["EDUCATION"].replace({code: 4 for code in EDUCATION_OTHER})
    df["MARRIAGE"] = df["MARRIAGE"].replace({code: 3 for code in MARRIAGE_OTHER})
    return df


def make_dataset(
    raw_path: Path | str = RAW_DATA_FILE, output_path: Path | str = PROCESSED_DATA_FILE
) -> Path:
    """Run the full raw -> processed transformation and persist the result."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = clean_dataset(load_raw_data(raw_path))
    df.to_csv(output_path, index=False)
    print(f"Processed dataset saved to {output_path} ({df.shape[0]} rows, {df.shape[1]} columns)")
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_path", nargs="?", default=str(RAW_DATA_FILE))
    parser.add_argument("output_path", nargs="?", default=str(PROCESSED_DATA_FILE))
    args = parser.parse_args(argv)
    make_dataset(args.raw_path, args.output_path)


if __name__ == "__main__":
    sys.exit(main())
