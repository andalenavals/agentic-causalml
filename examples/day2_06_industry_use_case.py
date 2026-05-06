from __future__ import annotations

import numpy as np

from _bootstrap import REPO_ROOT  # noqa: F401
from agentic_causalml.core import fit_t_learner, predict_cate
from agentic_causalml.reporting import print_metric, print_section, print_title
from agentic_causalml.simulate import make_retention_use_case_data


def run_example() -> dict[str, float]:
    data = make_retention_use_case_data()
    intervention_cost = 1.0

    learner = fit_t_learner(data["X"], data["T"], data["Y"], degree=2, l2=1.0)
    cate_hat = predict_cate(learner, data["X"])

    target_mask = cate_hat > intervention_cost
    high_risk_mask = data["X"][:, 1] > 0.6
    short_tenure_mask = data["X"][:, 0] < 1.5

    realized_net_value = float(np.mean((data["tau"] - intervention_cost) * target_mask))
    blanket_net_value = float(np.mean(data["tau"] - intervention_cost))

    print_title("Day 2.06 - Industry Use Case Session")
    print("Scenario: a retention team can offer a save incentive, but every intervention has a cost.")

    print_section("Overall decision metrics")
    print_metric("True average uplift", float(data["tau"].mean()))
    print_metric("Estimated uplift from CATEs", float(cate_hat.mean()))
    print_metric("Net value if contact everyone", blanket_net_value)
    print_metric("Net value if target by CATE", realized_net_value)

    print_section("Segments")
    print_metric("True uplift, high churn risk", float(data["tau"][high_risk_mask].mean()))
    print_metric("Predicted uplift, high churn risk", float(cate_hat[high_risk_mask].mean()))
    print_metric("True uplift, short tenure", float(data["tau"][short_tenure_mask].mean()))
    print_metric("Predicted uplift, short tenure", float(cate_hat[short_tenure_mask].mean()))
    print_metric("Share selected by targeting policy", float(np.mean(target_mask)))

    print_section("Takeaway")
    print("Industry use cases usually turn causal estimates into resource-allocation decisions.")
    print("The practical question is often not only whether the treatment works, but where it is worth paying for.")

    return {
        "topic": 2.06,
        "true_ate": float(data["tau"].mean()),
        "estimated_ate": float(cate_hat.mean()),
        "blanket_net_value": blanket_net_value,
        "targeted_net_value": realized_net_value,
    }


if __name__ == "__main__":
    run_example()
