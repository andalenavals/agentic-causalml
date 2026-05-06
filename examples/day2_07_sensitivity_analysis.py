from __future__ import annotations

from _bootstrap import REPO_ROOT  # noqa: F401
from agentic_causalml.core import linear_regression_effect
from agentic_causalml.reporting import print_metric, print_section, print_title
from agentic_causalml.simulate import make_hidden_confounding_data


def run_example() -> dict[str, float]:
    data = make_hidden_confounding_data()
    true_effect = float(data["tau"].mean())
    observed_estimate = linear_regression_effect(data["Y"], data["T"], data["X"])
    implied_bias = observed_estimate - true_effect

    delta_values = [0.05, 0.10, 0.20]
    gamma_values = [0.5, 1.0, 2.0]

    print_title("Day 2.07 - Sensitivity Analysis")
    print("Key idea: ask how large an unobserved confounder would have to be to change the conclusion.")

    print_section("Observed result")
    print_metric("True effect", true_effect)
    print_metric("Estimate without hidden confounder", observed_estimate)
    print_metric("Implied hidden-confounding bias", implied_bias)

    print_section("Simple tipping-point grid")
    print("delta = conditional prevalence gap of the hidden confounder between treated and control units")
    print("gamma = additive outcome shift caused by that hidden confounder")
    for delta in delta_values:
        for gamma in gamma_values:
            adjusted = observed_estimate - delta * gamma
            print_metric(f"Adjusted effect (delta={delta:.2f}, gamma={gamma:.1f})", adjusted)

    print_section("Takeaway")
    print("This is a lightweight benchmark, not a full formal sensitivity package.")
    print("Still, it gives an immediate sense of how much hidden bias would be required to overturn the estimate.")

    return {
        "topic": 2.07,
        "true_effect": true_effect,
        "observed_estimate": observed_estimate,
        "implied_bias": implied_bias,
    }


if __name__ == "__main__":
    run_example()
