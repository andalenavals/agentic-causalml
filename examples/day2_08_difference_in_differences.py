from __future__ import annotations

import numpy as np

from _bootstrap import REPO_ROOT  # noqa: F401
from agentic_causalml.core import difference_in_differences
from agentic_causalml.reporting import print_metric, print_section, print_title
from agentic_causalml.simulate import make_panel_did_data


def _group_time_mean(y: np.ndarray, group: np.ndarray, time: np.ndarray, target_group: float, target_time: int) -> float:
    mask = (group == target_group) & (time == target_time)
    return float(y[mask].mean())


def run_example() -> dict[str, float]:
    data = make_panel_did_data()
    did = difference_in_differences(data["Y"], data["group"], data["post"])
    true_effect = float(data["true_effect"][0])

    treated_post = float(data["Y"][(data["group"] == 1.0) & (data["post"] == 1.0)].mean())
    control_post = float(data["Y"][(data["group"] == 0.0) & (data["post"] == 1.0)].mean())
    naive_post_gap = treated_post - control_post

    pre_times = [0, 1, 2]
    treated_pre = np.array([_group_time_mean(data["Y"], data["group"], data["time"], 1.0, t) for t in pre_times])
    control_pre = np.array([_group_time_mean(data["Y"], data["group"], data["time"], 0.0, t) for t in pre_times])
    slope_treated = np.polyfit(pre_times, treated_pre, deg=1)[0]
    slope_control = np.polyfit(pre_times, control_pre, deg=1)[0]

    print_title("Day 2.08 - Difference-in-Differences")
    print("Key idea: compare changes over time, not just treated and control levels after treatment starts.")

    print_section("Results")
    print_metric("True treatment effect", true_effect)
    print_metric("Naive post-period gap", naive_post_gap)
    print_metric("Difference-in-differences estimate", did)

    print_section("Parallel-trends check")
    print_metric("Pre-trend slope, treated", float(slope_treated))
    print_metric("Pre-trend slope, control", float(slope_control))
    print_metric("Slope difference", float(slope_treated - slope_control))

    print_section("Takeaway")
    print("DiD removes stable group differences by focusing on changes over time.")
    print("The key identifying assumption is that, absent treatment, the groups would have followed parallel trends.")

    return {
        "topic": 2.08,
        "true_effect": true_effect,
        "naive_post_gap": naive_post_gap,
        "did_estimate": did,
    }


if __name__ == "__main__":
    run_example()
