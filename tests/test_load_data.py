from pathlib import Path

import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data, load_employee_data

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


def make_raw_df():
    """Three employees with messy values the cleaning step should fix."""
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            "department": [" Sales ", None, "HR"],
            "age": [30, 40, 50],
            "monthly_income": [4000, None, 6000],
            "job_satisfaction": [2, None, 4],
            "overtime": ["Yes ", None, "No"],
            "travel_frequency": [" Frequent", None, "Rarely"],
            "years_at_company": [1, 5, 10],
            "attrition": [" yes", "NO ", "No"],
        }
    )


# ---------- column validation ----------

def test_clean_rejects_missing_required_columns():
    df = make_raw_df().drop(columns=["overtime", "attrition"])
    with pytest.raises(ValueError, match="overtime") as error:
        clean_employee_data(df)
    assert "attrition" in str(error.value)


def test_clean_keeps_all_columns_and_rows():
    result = clean_employee_data(make_raw_df())
    assert list(result.columns) == REQUIRED_COLUMNS
    assert len(result) == 3


def test_clean_does_not_change_the_input():
    raw = make_raw_df()
    before = raw.copy()
    clean_employee_data(raw)
    pd.testing.assert_frame_equal(raw, before)


# ---------- cleaning rules ----------

def test_clean_strips_spaces_from_text_columns():
    result = clean_employee_data(make_raw_df())
    assert result.loc[0, "department"] == "Sales"
    assert result.loc[0, "overtime"] == "Yes"
    assert result.loc[0, "travel_frequency"] == "Frequent"


def test_clean_standardizes_attrition_to_yes_or_no():
    result = clean_employee_data(make_raw_df())
    assert result["attrition"].tolist() == ["Yes", "No", "No"]


def test_clean_fills_missing_values_with_documented_defaults():
    result = clean_employee_data(make_raw_df())
    filled = result.loc[1]
    assert filled["department"] == "Unknown"
    assert filled["overtime"] == "No"
    assert filled["travel_frequency"] == "Rarely"
    assert filled["job_satisfaction"] == 3
    assert filled["monthly_income"] == 5000  # median of 4000 and 6000


# ---------- the real dataset ----------

def test_real_dataset_is_valid_after_cleaning():
    df = clean_employee_data(load_employee_data(DATA_PATH))
    assert len(df) == 30
    assert df["employee_id"].is_unique
    assert not df[REQUIRED_COLUMNS].isna().any().any()
    assert set(df["attrition"]) == {"Yes", "No"}
    assert set(df["overtime"]) == {"Yes", "No"}
    assert set(df["travel_frequency"]) == {"Frequent", "Occasional", "Rarely"}
    assert df["job_satisfaction"].between(1, 4).all()
    assert (df["monthly_income"] > 0).all()
