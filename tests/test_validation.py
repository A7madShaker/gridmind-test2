import numpy as np
import pandas as pd

from services.waveform_service import (
    REQUIRED_COLUMNS,
    validate_waveform_dataframe,
)


def make_valid_dataframe(rows: int = 167) -> pd.DataFrame:
    data = {
        "voltage_phase_a": np.ones(rows),
        "voltage_phase_b": np.ones(rows),
        "voltage_phase_c": np.ones(rows),
        "current_phase_a": np.ones(rows),
        "current_phase_b": np.ones(rows),
        "current_phase_c": np.ones(rows),
    }

    return pd.DataFrame(data)


def test_valid_dataframe_passes_validation():
    df = make_valid_dataframe()

    validated_df, error = validate_waveform_dataframe(df)

    assert error is None
    assert validated_df is not None
    assert list(validated_df.columns) == REQUIRED_COLUMNS


def test_empty_dataframe_fails_validation():
    df = pd.DataFrame()

    validated_df, error = validate_waveform_dataframe(df)

    assert validated_df is None
    assert error["status"] == "invalid_input"
    assert error["error_code"] == "EMPTY_DATASET"


def test_missing_columns_fail_validation():
    df = make_valid_dataframe()
    df = df.drop(columns=["current_phase_c"])

    validated_df, error = validate_waveform_dataframe(df)

    assert validated_df is None
    assert error["status"] == "invalid_input"
    assert error["error_code"] == "MISSING_COLUMNS"
    assert "current_phase_c" in error["missing_columns"]


def test_non_numeric_values_fail_validation():
    df = make_valid_dataframe()
    # Cast first: pandas >= 2.1 refuses to put a string into a float64 column.
    df["voltage_phase_a"] = df["voltage_phase_a"].astype(object)
    df.loc[0, "voltage_phase_a"] = "bad-value"

    validated_df, error = validate_waveform_dataframe(df)

    assert validated_df is None
    assert error["status"] == "invalid_input"
    assert error["error_code"] == "NON_NUMERIC_OR_MISSING_VALUES"
    assert "voltage_phase_a" in error["invalid_columns"]


def test_missing_values_fail_validation():
    df = make_valid_dataframe()
    df.loc[0, "current_phase_b"] = np.nan

    validated_df, error = validate_waveform_dataframe(df)

    assert validated_df is None
    assert error["status"] == "invalid_input"
    assert error["error_code"] == "NON_NUMERIC_OR_MISSING_VALUES"
    assert "current_phase_b" in error["invalid_columns"]


def test_infinity_values_fail_validation():
    df = make_valid_dataframe()
    df.loc[0, "voltage_phase_c"] = np.inf

    validated_df, error = validate_waveform_dataframe(df)

    assert validated_df is None
    assert error["status"] == "invalid_input"
    assert error["error_code"] == "NON_FINITE_VALUES"
    assert "voltage_phase_c" in error["invalid_columns"]


def test_extra_columns_are_ignored():
    df = make_valid_dataframe()
    df["extra_column"] = 123

    validated_df, error = validate_waveform_dataframe(df)

    assert error is None
    assert validated_df is not None
    assert "extra_column" not in validated_df.columns
    assert list(validated_df.columns) == REQUIRED_COLUMNS

def test_bom_in_header_is_accepted():
    df = make_valid_dataframe().rename(columns={"voltage_phase_a": "\ufeffvoltage_phase_a"})

    validated_df, error = validate_waveform_dataframe(df)

    assert error is None
    assert list(validated_df.columns) == REQUIRED_COLUMNS
