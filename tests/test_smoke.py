from __future__ import annotations

import runpy
import sys
import unittest
from pathlib import Path


class ExampleSmokeTest(unittest.TestCase):
    def test_examples_return_result_dict(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        examples_dir = repo_root / "examples"

        if str(examples_dir) not in sys.path:
            sys.path.insert(0, str(examples_dir))

        example_files = [
            "day1_01_introduction.py",
            "day1_02_double_ml.py",
            "day1_03_heterogeneous_treatment_effects.py",
            "day1_04_workflow_and_hands_on.py",
            "day2_05_causal_models_and_extensions.py",
            "day2_06_industry_use_case.py",
            "day2_07_sensitivity_analysis.py",
            "day2_08_difference_in_differences.py",
        ]

        for file_name in example_files:
            namespace = runpy.run_path(examples_dir / file_name)
            result = namespace["run_example"]()
            self.assertIsInstance(result, dict)
            self.assertIn("topic", result)


if __name__ == "__main__":
    unittest.main()
