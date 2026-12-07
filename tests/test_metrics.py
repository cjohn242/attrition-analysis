"""Tests for the attrition metrics.

Most tests use one small, made-up table of 8 employees (see `sample_employees`).
Its expected answers were worked out by hand and are written next to each test,
so you can check the math yourself.
"""

import pandas as pd
import pytest

from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample_employees():
    """8 employees, 4 of whom left (ids 1, 2, 3 and 6).

    id  department  overtime  satisfaction  income  left?
    1   Sales       Yes       1             3000    Yes
    2   Sales       Yes       2             4000    Yes
    3   Sales       No        3             5000    Yes
    4   Sales       No        3             6000    No
    5   HR          No        4             7000    No
    6   HR          Yes       2             5000    Yes
    7   IT          No        3             8000    No
    8   IT          No        4             9000    No
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "Sales", "HR", "HR", "IT", "IT"],
            "overtime": ["Yes", "Yes", "No", "No", "No", "Yes", "No", "No"],
            "job_satisfaction": [1, 2, 3, 3, 4, 2, 3, 4],
            "monthly_income": [3000, 4000, 5000, 6000, 7000, 5000, 8000, 9000],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "Yes", "No", "No"],
        }
    )


def rates_by(table, column):
    """Turn a grouped result into a simple {group: attrition_rate} dict."""
    return dict(zip(table[column], table["attrition_rate"]))


# ---------------------------------------------------------------------------
# attrition_rate: the overall percent of employees who left
# ---------------------------------------------------------------------------

def test_attrition_rate_sample(sample_employees):
    # 4 leavers / 8 employees = 50%
    assert attrition_rate(sample_employees) == 50.0


def test_attrition_rate_rounds_to_two_decimals():
    # 1 leaver / 3 employees = 33.333...% -> 33.33
    df = pd.DataFrame({"attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_everyone_or_no_one_leaves():
    assert attrition_rate(pd.DataFrame({"attrition": ["Yes", "Yes"]})) == 100.0
    assert attrition_rate(pd.DataFrame({"attrition": ["No", "No"]})) == 0.0


def test_attrition_rate_empty_table_returns_zero():
    # Previously crashed with ZeroDivisionError (e.g. filtering to an empty group).
    assert attrition_rate(pd.DataFrame({"attrition": []})) == 0.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_values(sample_employees):
    result = attrition_by_department(sample_employees)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]
    # Sales 3/4 = 75%, HR 1/2 = 50%, IT 0/2 = 0%
    assert rates_by(result, "department") == {"Sales": 75.0, "HR": 50.0, "IT": 0.0}
    assert dict(zip(result["department"], result["employees"])) == {"Sales": 4, "HR": 2, "IT": 2}


def test_attrition_by_department_sorted_highest_rate_first(sample_employees):
    result = attrition_by_department(sample_employees)
    assert list(result["department"]) == ["Sales", "HR", "IT"]


def test_attrition_by_department_counts_employees_with_missing_id():
    # 3 employees, 2 left -> 66.67%. A blank ID must not drop someone from the headcount
    # (previously reported 2 employees and a 100% rate).
    df = pd.DataFrame(
        {
            "employee_id": [1, None, 3],
            "department": ["Sales", "Sales", "Sales"],
            "attrition": ["Yes", "Yes", "No"],
        }
    )
    result = attrition_by_department(df)
    assert result.loc[0, "employees"] == 3
    assert result.loc[0, "attrition_rate"] == 66.67


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_values(sample_employees):
    result = attrition_by_overtime(sample_employees)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]
    # Overtime Yes: ids 1, 2, 6 all left -> 3/3 = 100%
    # Overtime No: ids 3, 4, 5, 7, 8; only id 3 left -> 1/5 = 20%
    assert rates_by(result, "overtime") == {"Yes": 100.0, "No": 20.0}


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_values(sample_employees):
    result = average_income_by_attrition(sample_employees)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    # Leavers: (3000 + 4000 + 5000 + 5000) / 4 = 4250
    # Stayers: (6000 + 7000 + 8000 + 9000) / 4 = 7500
    averages = dict(zip(result["attrition"], result["avg_monthly_income"]))
    assert averages == {"Yes": 4250.0, "No": 7500.0}


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_values(sample_employees):
    result = satisfaction_summary(sample_employees)
    assert list(result.columns) == ["job_satisfaction", "employees", "leavers", "attrition_rate"]
    # Level 1: 1/1 = 100%   Level 2: 2/2 = 100%
    # Level 3: 1/3 = 33.33% Level 4: 0/2 = 0%
    assert rates_by(result, "job_satisfaction") == {1: 100.0, 2: 100.0, 3: 33.33, 4: 0.0}


def test_satisfaction_summary_rate_uses_group_size():
    # Guards the earlier bug where the rate was divided by ALL leavers in the company.
    # Level 1: 2 of 2 left (100%). Level 4: 1 of 4 left (25%).
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 100.0
    assert result.loc[4, "attrition_rate"] == 25.0


def test_satisfaction_summary_sorted_low_to_high(sample_employees):
    result = satisfaction_summary(sample_employees)
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Consistency checks that apply to every grouped breakdown
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "metric, group_column",
    [
        (attrition_by_department, "department"),
        (attrition_by_overtime, "overtime"),
        (satisfaction_summary, "job_satisfaction"),
    ],
)
def test_breakdowns_add_up_to_company_totals(sample_employees, metric, group_column):
    """Every employee and every leaver should appear in exactly one group."""
    result = metric(sample_employees)
    assert result["employees"].sum() == len(sample_employees)
    assert result["leavers"].sum() == (sample_employees["attrition"] == "Yes").sum()
    assert result["attrition_rate"].between(0, 100).all()
