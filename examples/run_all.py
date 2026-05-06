from __future__ import annotations

import runpy
from pathlib import Path

from _bootstrap import REPO_ROOT


EXAMPLE_FILES = [
    "day1_01_introduction.py",
    "day1_02_double_ml.py",
    "day1_03_heterogeneous_treatment_effects.py",
    "day1_04_workflow_and_hands_on.py",
    "day2_05_causal_models_and_extensions.py",
    "day2_06_industry_use_case.py",
    "day2_07_sensitivity_analysis.py",
    "day2_08_difference_in_differences.py",
]


def main() -> None:
    examples_dir = Path(__file__).resolve().parent
    for file_name in EXAMPLE_FILES:
        namespace = runpy.run_path(examples_dir / file_name)
        namespace["run_example"]()


if __name__ == "__main__":
    main()
