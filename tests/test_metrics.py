import pandas as pd
from src.metrics import attrition_rate, attrition_by_department, satisfaction_summary


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rate_is_share_of_each_group():
    # Level 1: 2 of 2 left (100%). Level 4: 1 of 4 left (25%).
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result.columns) == ["job_satisfaction", "employees", "leavers", "attrition_rate"]
    assert result["attrition_rate"].tolist() == [100.0, 25.0]
