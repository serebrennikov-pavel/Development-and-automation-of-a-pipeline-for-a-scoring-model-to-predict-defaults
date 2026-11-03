"""Tests for the Pandera validation suite (incoming-data contract)."""

import pandera.errors
import pytest

from credit_scoring.config import TARGET_COLUMN
from credit_scoring.data.validation import validate_dataset


def test_valid_dataframe_passes(valid_df):
    validated = validate_dataset(valid_df)
    assert len(validated) == len(valid_df)


def test_null_values_are_rejected(valid_df):
    broken = valid_df.copy()
    broken.loc[0, "LIMIT_BAL"] = None
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_dataset(broken)


def test_out_of_range_age_is_rejected(valid_df):
    broken = valid_df.copy()
    broken.loc[1, "AGE"] = 5  # below the 18-year business minimum
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_dataset(broken)


def test_unknown_education_code_is_rejected(valid_df):
    broken = valid_df.copy()
    broken.loc[2, "EDUCATION"] = 9  # undocumented category
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_dataset(broken)


def test_invalid_target_is_rejected(valid_df):
    broken = valid_df.copy()
    broken.loc[3, TARGET_COLUMN] = 2  # only 0/1 are legitimate
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_dataset(broken)


def test_unexpected_column_is_rejected(valid_df):
    broken = valid_df.copy()
    broken["SURPRISE"] = 1
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_dataset(broken)


def test_missing_column_is_rejected(valid_df):
    broken = valid_df.drop(columns=["SEX"])
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_dataset(broken)


def test_negative_payment_is_rejected(valid_df):
    broken = valid_df.copy()
    broken.loc[4, "PAY_AMT1"] = -100
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_dataset(broken)
