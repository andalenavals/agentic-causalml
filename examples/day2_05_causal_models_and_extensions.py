from __future__ import annotations

from _bootstrap import REPO_ROOT  # noqa: F401
from agentic_causalml.core import linear_regression_effect, two_stage_least_squares
from agentic_causalml.reporting import print_metric, print_section, print_title
from agentic_causalml.simulate import make_iv_data


def run_example() -> dict[str, float]:
    data = make_iv_data()
    true_effect = float(data["tau"].mean())
    ols_effect = linear_regression_effect(data["Y"], data["T"], data["X"])
    iv_effect, first_stage = two_stage_least_squares(data["Y"], data["T"], data["Z"], data["X"])

    print_title("Day 2.05 - Causal Models and Extensions")
    print("Key idea: when backdoor adjustment fails because of hidden confounding, we may need a different causal design.")

    print_section("Backdoor vs. IV")
    print_metric("True effect", true_effect)
    print_metric("OLS with observed controls", ols_effect)
    print_metric("IV / 2SLS estimate", iv_effect)
    print_metric("First-stage instrument strength", first_stage)

    print_section("Takeaway")
    print("OLS stays biased here because an unobserved variable affects both treatment and outcome.")
    print("The instrument moves treatment but is otherwise excluded from the outcome, which lets 2SLS recover the causal effect.")

    return {
        "topic": 2.05,
        "true_effect": true_effect,
        "ols_effect": ols_effect,
        "iv_effect": iv_effect,
        "first_stage": first_stage,
    }


if __name__ == "__main__":
    run_example()
