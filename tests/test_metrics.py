from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture
def sample_df():
    """Nine employees with hand-checkable results.

    Overall: 3 of 9 left (33.33%).
    Department: Sales 2/3 (66.67%), HR 1/4 (25%), IT 0/2 (0%).
    Overtime: Yes 3/4 (75%), No 0/5 (0%).
    Income: leavers average 4000.00, stayers 39502 / 6 = 6583.67.
    Satisfaction: 1 -> 1/1, 2 -> 2/3, 3 -> 0/2, 4 -> 0/3.
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR", "HR", "IT", "IT"],
            "overtime": ["Yes", "Yes", "No", "Yes", "Yes", "No", "No", "No", "No"],
            "monthly_income": [3000, 4000, 6000, 5000, 7000, 8000, 5000, 6500, 7002],
            "job_satisfaction": [1, 2, 3, 2, 2, 4, 3, 4, 4],
            "attrition": ["Yes", "Yes", "No", "Yes", "No", "No", "No", "No", "No"],
        }
    )


@pytest.fixture
def real_df():
    return clean_employee_data(load_employee_data(DATA_PATH))


# ---------- attrition_rate ----------

def test_attrition_rate_rounds_to_two_decimals(sample_df):
    assert attrition_rate(sample_df) == 33.33


def test_attrition_rate_is_zero_when_nobody_leaves(sample_df):
    sample_df["attrition"] = "No"
    assert attrition_rate(sample_df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves(sample_df):
    sample_df["attrition"] = "Yes"
    assert attrition_rate(sample_df) == 100.0


# ---------- attrition_by_department ----------

def test_attrition_by_department_values(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]
    assert result["department"].tolist() == ["Sales", "HR", "IT"]  # highest rate first
    assert result["employees"].tolist() == [3, 4, 2]
    assert result["leavers"].tolist() == [2, 1, 0]
    assert result["attrition_rate"].tolist() == [66.67, 25.0, 0.0]


# ---------- attrition_by_overtime ----------

def test_attrition_by_overtime_values(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]
    assert result["overtime"].tolist() == ["No", "Yes"]
    assert result["employees"].tolist() == [5, 4]
    assert result["leavers"].tolist() == [0, 3]
    assert result["attrition_rate"].tolist() == [0.0, 75.0]


# ---------- average_income_by_attrition ----------

def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    assert result["attrition"].tolist() == ["No", "Yes"]
    assert result["avg_monthly_income"].tolist() == [6583.67, 4000.0]


# ---------- satisfaction_summary ----------

def test_satisfaction_summary_values(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == ["job_satisfaction", "employees", "leavers", "attrition_rate"]
    assert result["job_satisfaction"].tolist() == [1, 2, 3, 4]  # lowest score first
    assert result["employees"].tolist() == [1, 3, 2, 3]
    assert result["leavers"].tolist() == [1, 2, 0, 0]
    # Rate is leavers / employees in that group, not a share of all leavers
    assert result["attrition_rate"].tolist() == [100.0, 66.67, 0.0, 0.0]


# ---------- consistency checks on the real dataset ----------

@pytest.mark.parametrize(
    "summary_func",
    [attrition_by_department, attrition_by_overtime, satisfaction_summary],
)
def test_breakdowns_account_for_every_employee_and_leaver(real_df, summary_func):
    result = summary_func(real_df)
    assert result["employees"].sum() == len(real_df)
    assert result["leavers"].sum() == (real_df["attrition"] == "Yes").sum()
    assert result["attrition_rate"].between(0, 100).all()


def test_real_dataset_headline_results(real_df):
    # Pinned results for data/employees.csv; update these if the data changes.
    assert len(real_df) == 30
    assert attrition_rate(real_df) == 43.33

    overtime = attrition_by_overtime(real_df).set_index("overtime")["attrition_rate"]
    assert overtime.to_dict() == {"No": 0.0, "Yes": 100.0}

    income = average_income_by_attrition(real_df).set_index("attrition")["avg_monthly_income"]
    assert income.to_dict() == {"No": 6311.76, "Yes": 4415.38}
