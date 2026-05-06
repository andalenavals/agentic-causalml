from __future__ import annotations

from _bootstrap import REPO_ROOT  # noqa: F401
from agentic_causalml.core import dml_ate, difference_in_means, g_formula_ate
from agentic_causalml.reporting import print_metric, print_section, print_title
from agentic_causalml.simulate import make_dml_data


def run_example() -> dict[str, float]:
    data = make_dml_data()
    true_ate = float(data["tau"].mean())
    naive = difference_in_means(data["Y"], data["T"])
    g_formula, _, _ = g_formula_ate(data["X"], data["T"], data["Y"], degree=2, l2=1.0)
    dml_estimate, dml_se, _, _ = dml_ate(data["X"], data["T"], data["Y"], seed=42)

    print_title("Day 1.02 - Basics of Double Machine Learning")
    print("Key idea: use flexible nuisance models for outcome and treatment, then estimate the effect on residualized data.")

    print_section("Results")
    print_metric("True ATE", true_ate)
    print_metric("Naive difference in means", naive)
    print_metric("G-formula estimate", g_formula)
    print_metric("DML estimate", dml_estimate)
    print_metric("Approximate DML std. error", dml_se)

    print_section("Takeaway")
    print("DML is helpful when the confounding structure is nonlinear and the nuisance functions are hard to write down by hand.")
    print("Cross-fitting helps prevent the same data from both learning and evaluating the nuisance corrections.")

    return {
        "topic": 1.02,
        "true_ate": true_ate,
        "naive": naive,
        "g_formula": g_formula,
        "dml_estimate": dml_estimate,
        "dml_se": dml_se,
    }


if __name__ == "__main__":
    run_example()
