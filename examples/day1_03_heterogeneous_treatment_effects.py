from __future__ import annotations

import numpy as np

from _bootstrap import REPO_ROOT  # noqa: F401
from agentic_causalml.core import fit_t_learner, predict_cate
from agentic_causalml.reporting import print_metric, print_section, print_title
from agentic_causalml.simulate import make_heterogeneous_effects_data


def run_example() -> dict[str, float]:
    data = make_heterogeneous_effects_data()
    learner = fit_t_learner(data["X"], data["T"], data["Y"], degree=2, l2=1.0)
    cate_hat = predict_cate(learner, data["X"])
    cate_rmse = float(np.sqrt(np.mean((cate_hat - data["tau"]) ** 2)))

    positive_usage = data["X"][:, 0] > 0.0
    true_high_usage = float(data["tau"][positive_usage].mean())
    pred_high_usage = float(cate_hat[positive_usage].mean())
    true_low_usage = float(data["tau"][~positive_usage].mean())
    pred_low_usage = float(cate_hat[~positive_usage].mean())

    treat_if_positive = cate_hat > 0.0
    policy_value = float(np.mean(data["tau"] * treat_if_positive))
    treat_everyone_value = float(np.mean(data["tau"]))

    print_title("Day 1.03 - Heterogeneous Treatment Effects")
    print("Key idea: the effect is not always one number. We often care about how treatment impact changes by customer or context.")

    print_section("Overall fit")
    print_metric("True ATE", float(data["tau"].mean()))
    print_metric("Estimated ATE from CATEs", float(cate_hat.mean()))
    print_metric("CATE RMSE", cate_rmse)

    print_section("Subgroup comparison")
    print_metric("True effect, high-usage group", true_high_usage)
    print_metric("Predicted effect, high-usage group", pred_high_usage)
    print_metric("True effect, low-usage group", true_low_usage)
    print_metric("Predicted effect, low-usage group", pred_low_usage)

    print_section("Targeting view")
    print_metric("Average value if treat everyone", treat_everyone_value)
    print_metric("Average value if treat only positive CATEs", policy_value)

    print_section("Takeaway")
    print("HTE models let us move from average uplift to targeted decisions.")
    print("In practice, the point is not just better prediction of CATEs, but better treatment policies.")

    return {
        "topic": 1.03,
        "true_ate": float(data["tau"].mean()),
        "cate_rmse": cate_rmse,
        "treat_everyone_value": treat_everyone_value,
        "policy_value": policy_value,
    }


if __name__ == "__main__":
    run_example()
