import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_report_script_runs_and_prints_every_section():
    result = subprocess.run(
        [sys.executable, "src/analyze_attrition.py"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for section in [
        "Overall Attrition Rate",
        "Attrition by Department",
        "Attrition by Overtime",
        "Average Monthly Income by Attrition",
        "Job Satisfaction Summary",
    ]:
        assert section in result.stdout
    assert "43.33%" in result.stdout
