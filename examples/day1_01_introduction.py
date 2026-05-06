from __future__ import annotations

from _bootstrap import REPO_ROOT  # noqa: F401
from agentic_causalml.core import difference_in_means, g_formula_ate
from agentic_causalml.reporting import print_metric, print_section, print_title
from agentic_causalml.simulate import make_confounding_data


def run_example() -> dict[str, float]:
    observational = make_confounding_data(randomized=False)
    randomized = make_confounding_data(seed=8, randomized=True)

    true_ate = float(observational["tau"].mean())
    naive_observational = difference_in_means(observational["Y"], observational["T"])
    adjusted_observational, _, _ = g_formula_ate(
        observational["X"], observational["T"], observational["Y"], degree=2, l2=1.0
    )
    randomized_difference = difference_in_means(randomized["Y"], randomized["T"])

    print_title("Day 1.01 - Introduction to Causality")
    print("Key idea: prediction asks what will happen, while causality asks what would happen under an intervention.")

    print_section("Observational data")
    print_metric("True ATE", true_ate)
    print_metric("Naive difference in means", naive_observational)
    print_metric("Backdoor-adjusted estimate", adjusted_observational)

    print_section("Randomized benchmark")
    print_metric("True ATE", float(randomized["tau"].mean()))
    print_metric("Difference in means", randomized_difference)

    print_section("Takeaway")
    print("The naive observational contrast is biased because treatment depends on variables that also affect the outcome.")
    print("Once we adjust for those confounders, the estimate moves much closer to the true average treatment effect.")

    return {
        "topic": 1.01,
        "true_ate": true_ate,
        "naive_observational": naive_observational,
        "adjusted_observational": adjusted_observational,
        "randomized_difference": randomized_difference,
    }


if __name__ == "__main__":
    run_example()
