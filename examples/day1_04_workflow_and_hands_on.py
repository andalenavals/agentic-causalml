from __future__ import annotations

import numpy as np

from _bootstrap import REPO_ROOT  # noqa: F401
from agentic_causalml.core import dml_ate
from agentic_causalml.reporting import print_metric, print_section, print_title
from agentic_causalml.simulate import make_marketing_workflow_data


def run_example() -> dict[str, float]:
    data = make_marketing_workflow_data()
    dml_estimate, dml_se, _, e_hat = dml_ate(data["X"], data["T"], data["Y"], seed=21)
    true_ate = float(data["tau"].mean())
    overlap_score = float(np.mean((e_hat > 0.1) & (e_hat < 0.9)))

    email_mask = data["X"][:, 4] == 1.0
    non_email_mask = ~email_mask

    print_title("Day 1.04 - Workflow and Hands-on Example")
    print("Question: what is the incremental profit effect of sending a coupon in this observational marketing dataset?")

    print_section("Workflow")
    print("1. Define the estimand: average treatment effect on profit.")
    print("2. List confounders: spend, engagement, price sensitivity, loyalty, and channel.")
    print("3. Check overlap: estimate whether similar customers appear in both treatment states.")
    print("4. Estimate the effect with a method that can handle nonlinear nuisance structure.")

    print_section("Diagnostics")
    print_metric("True ATE", true_ate)
    print_metric("DML estimate", dml_estimate)
    print_metric("Approximate DML std. error", dml_se)
    print_metric("Share of units with good overlap", overlap_score)

    print_section("Simple subgroup view")
    print_metric("True ATE, email channel", float(data["tau"][email_mask].mean()))
    print_metric("True ATE, non-email channel", float(data["tau"][non_email_mask].mean()))
    print_metric("Average propensity", float(np.mean(e_hat)))

    print_section("Takeaway")
    print("A causal workflow is more than running an estimator.")
    print("It starts with the intervention, the confounding story, and the overlap check, then ends with a decision-relevant estimate.")

    return {
        "topic": 1.04,
        "true_ate": true_ate,
        "dml_estimate": dml_estimate,
        "dml_se": dml_se,
        "good_overlap_share": overlap_score,
    }


if __name__ == "__main__":
    run_example()
