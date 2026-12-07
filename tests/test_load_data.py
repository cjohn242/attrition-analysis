"""Tests for loading and cleaning the employee data, plus a check on the real CSV."""

import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data, load_employee_data
from src.metrics import attrition_rate, attrition_by_department


def make_raw_row(**overrides):
    """One valid raw employee row; pass keyword arguments to change fields."""
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 3,
        "overtime": "No",
        "travel_frequency": "Rarely",
        "years_at_company": 2,
        "attrition": "No",
    }
    row.update(overrides)
    return row


def test_clean_raises_when_a_required_column_is_missing():
    df = pd.DataFrame([make_raw_row()]).drop(columns=["attrition"])
    with pytest.raises(ValueError, match="attrition"):
        clean_employee_data(df)


def test_clean_standardizes_attrition_values():
    # " yes", "NO " etc. must become "Yes"/"No", or the metrics would not count them.
    df = pd.DataFrame([make_raw_row(attrition=" yes"), make_raw_row(attrition="NO ")])
    cleaned = clean_employee_data(df)
    assert list(cleaned["attrition"]) == ["Yes", "No"]


def test_clean_strips_spaces_from_text_columns():
    df = pd.DataFrame([make_raw_row(department=" Sales ", overtime="Yes ", travel_frequency=" Frequent")])
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Sales"
    assert cleaned.loc[0, "overtime"] == "Yes"
    assert cleaned.loc[0, "travel_frequency"] == "Frequent"


def test_clean_fills_missing_values_with_documented_defaults():
    df = pd.DataFrame(
        [
            make_raw_row(
                department=None,
                overtime=None,
                travel_frequency=None,
                job_satisfaction=None,
                monthly_income=None,
            ),
            make_raw_row(monthly_income=4000),
            make_raw_row(monthly_income=6000),
        ]
    )
    cleaned = clean_employee_data(df)
    first = cleaned.loc[0]
    assert first["department"] == "Unknown"
    assert first["overtime"] == "No"
    assert first["travel_frequency"] == "Rarely"
    assert first["job_satisfaction"] == 3
    assert first["monthly_income"] == 5000  # median of 4000 and 6000


def test_clean_does_not_change_the_original_table():
    df = pd.DataFrame([make_raw_row(department=" Sales ")])
    clean_employee_data(df)
    assert df.loc[0, "department"] == " Sales "


# ---------------------------------------------------------------------------
# The real dataset: catches accidental changes to the file or the pipeline
# ---------------------------------------------------------------------------

def test_real_dataset_loads_and_matches_known_results():
    df = clean_employee_data(load_employee_data("data/employees.csv"))
    assert len(df) == 30
    assert set(REQUIRED_COLUMNS).issubset(df.columns)
    assert set(df["attrition"]) == {"Yes", "No"}
    assert attrition_rate(df) == 43.33
    top = attrition_by_department(df).iloc[0]
    assert top["attrition_rate"] == 60.0
