from __future__ import annotations

import numpy as np

from .core import sigmoid


def make_confounding_data(n: int = 4000, seed: int = 7, randomized: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x = np.column_stack([x1, x2])

    tau = 1.2 + 0.4 * x2
    baseline = 2.0 + 0.9 * x1 - 0.7 * x2 + 0.8 * x1 * x2 - 0.3 * x2**2
    propensity = np.full(n, 0.5) if randomized else sigmoid(-0.1 + 1.0 * x1 - 0.9 * x2)
    t = rng.binomial(1, propensity)
    y = baseline + tau * t + rng.normal(scale=1.0, size=n)

    return {
        "X": x,
        "T": t.astype(float),
        "Y": y,
        "tau": tau,
        "propensity": propensity,
        "feature_names": np.array(["motivation", "prior_need"]),
    }


def make_dml_data(n: int = 4000, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    x = np.column_stack([x1, x2, x3])

    tau = 2.0 + 0.1 * x2
    baseline = 1.5 + x1**2 - 0.8 * x2 + 0.6 * np.sin(2.0 * x3) + 0.7 * x1 * x2
    propensity = sigmoid(0.4 * np.sin(x1) + 0.8 * x2 - 0.5 * x3**2)
    t = rng.binomial(1, propensity)
    y = baseline + tau * t + rng.normal(scale=1.0, size=n)

    return {
        "X": x,
        "T": t.astype(float),
        "Y": y,
        "tau": tau,
        "propensity": propensity,
        "feature_names": np.array(["signal_a", "signal_b", "signal_c"]),
    }


def make_heterogeneous_effects_data(n: int = 4000, seed: int = 13) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    x = np.column_stack([x1, x2, x3])

    tau = -0.2 + 1.3 * (x1 > 0.0) + 0.7 * x2 - 0.4 * (x3 < -0.5)
    baseline = 1.2 + 0.6 * x1 - 0.9 * x2 + 0.4 * x3 + 0.6 * x1 * x3
    propensity = sigmoid(-0.2 + 0.7 * x1 - 0.4 * x2 + 0.3 * x3)
    t = rng.binomial(1, propensity)
    y = baseline + tau * t + rng.normal(scale=1.0, size=n)

    return {
        "X": x,
        "T": t.astype(float),
        "Y": y,
        "tau": tau,
        "propensity": propensity,
        "feature_names": np.array(["usage", "price_sensitivity", "complexity"]),
    }


def make_marketing_workflow_data(n: int = 5000, seed: int = 17) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    spend = rng.gamma(shape=2.0, scale=40.0, size=n) / 100.0
    engagement = rng.uniform(0.0, 1.0, size=n)
    price_sensitivity = rng.normal(size=n)
    loyalty = rng.beta(2.5, 2.0, size=n)
    email_channel = rng.binomial(1, 0.55, size=n).astype(float)
    x = np.column_stack([spend, engagement, price_sensitivity, loyalty, email_channel])

    tau = 3.0 + 2.0 * engagement + 1.5 * price_sensitivity - 2.2 * loyalty - 1.0 * email_channel
    baseline = 15.0 + 6.0 * loyalty + 0.7 * spend - 5.0 * price_sensitivity + 3.0 * engagement
    propensity = sigmoid(-0.5 + 1.4 * price_sensitivity + 0.9 * (1.0 - loyalty) + 0.4 * email_channel)
    t = rng.binomial(1, propensity)
    y = baseline + tau * t + rng.normal(scale=3.0, size=n)

    return {
        "X": x,
        "T": t.astype(float),
        "Y": y,
        "tau": tau,
        "propensity": propensity,
        "feature_names": np.array(
            ["normalized_spend", "engagement", "price_sensitivity", "loyalty", "email_channel"]
        ),
    }


def make_retention_use_case_data(n: int = 5000, seed: int = 19) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tenure_years = rng.gamma(shape=2.5, scale=1.2, size=n)
    churn_risk = rng.beta(2.0, 2.5, size=n)
    margin = rng.normal(loc=20.0, scale=4.5, size=n) / 20.0
    support_load = rng.poisson(lam=2.0, size=n) / 5.0
    x = np.column_stack([tenure_years, churn_risk, margin, support_load])

    tau = -0.6 + 4.0 * churn_risk + 1.2 * (tenure_years < 1.5) + 0.8 * support_load
    baseline = 12.0 + 2.5 * margin + 1.2 * tenure_years - 4.5 * churn_risk - 1.5 * support_load
    propensity = sigmoid(-0.8 + 2.6 * churn_risk + 0.6 * support_load - 0.5 * tenure_years)
    t = rng.binomial(1, propensity)
    y = baseline + tau * t + rng.normal(scale=2.0, size=n)

    return {
        "X": x,
        "T": t.astype(float),
        "Y": y,
        "tau": tau,
        "propensity": propensity,
        "feature_names": np.array(["tenure_years", "churn_risk", "margin_index", "support_load"]),
    }


def make_hidden_confounding_data(n: int = 4000, seed: int = 23) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    hidden_u = rng.binomial(1, sigmoid(0.6 * x1))
    x = np.column_stack([x1, x2])

    tau = np.full(n, 1.5)
    propensity = sigmoid(-0.3 + 0.9 * x1 + 0.8 * hidden_u)
    t = rng.binomial(1, propensity)
    y = 1.0 + tau * t + 0.9 * x1 - 0.6 * x2 + 1.4 * hidden_u + rng.normal(scale=1.0, size=n)

    return {
        "X": x,
        "T": t.astype(float),
        "Y": y,
        "tau": tau,
        "hidden_u": hidden_u.astype(float),
        "propensity": propensity,
        "feature_names": np.array(["observable_signal", "seasonality"]),
    }


def make_iv_data(n: int = 4000, seed: int = 29) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x = x1[:, None]
    hidden_u = rng.normal(size=n)
    z = rng.binomial(1, 0.5, size=n)

    latent_t = -0.2 + 0.9 * z + 0.8 * hidden_u + 0.6 * x1 + rng.normal(scale=0.8, size=n)
    t = (latent_t > 0.0).astype(float)
    tau = np.full(n, 2.5)
    y = 1.0 + tau * t + 0.8 * x1 + 1.3 * hidden_u + rng.normal(scale=1.0, size=n)

    return {
        "X": x,
        "T": t,
        "Y": y,
        "Z": z.astype(float),
        "tau": tau,
        "hidden_u": hidden_u,
        "feature_names": np.array(["customer_quality"]),
    }


def make_panel_did_data(
    n_units: int = 400,
    n_periods: int = 6,
    treated_start: int = 3,
    seed: int = 31,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    group_per_unit = np.concatenate(
        [
            np.zeros(n_units // 2, dtype=float),
            np.ones(n_units - n_units // 2, dtype=float),
        ]
    )
    unit_ids = np.repeat(np.arange(n_units), n_periods)
    time = np.tile(np.arange(n_periods), n_units)
    group = np.repeat(group_per_unit, n_periods)
    post = (time >= treated_start).astype(float)
    unit_fe = np.repeat(rng.normal(scale=1.0, size=n_units), n_periods)

    common_trend = 0.7 * time
    seasonality = 0.3 * np.sin(time)
    true_effect = 2.0
    treatment_effect = true_effect * group * post

    y = 5.0 + unit_fe + common_trend + seasonality + 0.4 * group + treatment_effect
    y = y + rng.normal(scale=1.0, size=len(y))

    return {
        "unit_id": unit_ids.astype(float),
        "time": time.astype(float),
        "group": group,
        "post": post,
        "Y": y,
        "true_effect": np.full(len(y), true_effect),
    }
