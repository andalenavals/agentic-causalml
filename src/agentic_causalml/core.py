from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RidgeModel:
    coef: np.ndarray
    degree: int
    l2: float
    mean: np.ndarray
    scale: np.ndarray


@dataclass
class TLearner:
    treated_model: RidgeModel
    control_model: RidgeModel


def _ensure_2d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def add_intercept(x: np.ndarray) -> np.ndarray:
    arr = _ensure_2d(x)
    return np.column_stack([np.ones(arr.shape[0]), arr])


def polynomial_features(x: np.ndarray, degree: int = 2) -> np.ndarray:
    arr = _ensure_2d(x)
    features = [arr]

    if degree >= 2:
        for column in range(arr.shape[1]):
            features.append((arr[:, column : column + 1] ** 2))
        for left in range(arr.shape[1]):
            for right in range(left + 1, arr.shape[1]):
                features.append((arr[:, left] * arr[:, right])[:, None])

    if degree >= 3:
        for column in range(arr.shape[1]):
            features.append((arr[:, column : column + 1] ** 3))

    return np.column_stack(features)


def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = _ensure_2d(x)
    mean = arr.mean(axis=0)
    scale = arr.std(axis=0)
    scale[scale == 0.0] = 1.0
    return (arr - mean) / scale, mean, scale


def _transform_with_training_scale(
    x: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    degree: int,
) -> np.ndarray:
    arr = _ensure_2d(x)
    scaled = (arr - mean) / scale
    return add_intercept(polynomial_features(scaled, degree=degree))


def fit_ridge(x: np.ndarray, y: np.ndarray, degree: int = 2, l2: float = 1.0) -> RidgeModel:
    scaled_x, mean, scale = _standardize(x)
    design = add_intercept(polynomial_features(scaled_x, degree=degree))
    penalty = np.eye(design.shape[1]) * l2
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ np.asarray(y, dtype=float))
    return RidgeModel(coef=coef, degree=degree, l2=l2, mean=mean, scale=scale)


def predict_ridge(model: RidgeModel, x: np.ndarray) -> np.ndarray:
    design = _transform_with_training_scale(x, model.mean, model.scale, model.degree)
    return design @ model.coef


def fit_linear_model(design: np.ndarray, y: np.ndarray, l2: float = 1e-8) -> np.ndarray:
    matrix = add_intercept(design)
    penalty = np.eye(matrix.shape[1]) * l2
    penalty[0, 0] = 0.0
    return np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ np.asarray(y, dtype=float))


def predict_linear_model(coef: np.ndarray, design: np.ndarray) -> np.ndarray:
    return add_intercept(design) @ coef


def difference_in_means(y: np.ndarray, t: np.ndarray) -> float:
    treated = np.asarray(t) == 1
    control = ~treated
    return float(np.asarray(y)[treated].mean() - np.asarray(y)[control].mean())


def make_treatment_design(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    features = _ensure_2d(x)
    treatment = np.asarray(t, dtype=float).reshape(-1, 1)
    interactions = features * treatment
    return np.column_stack([features, treatment, interactions])


def g_formula_ate(
    x: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    degree: int = 2,
    l2: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    model = fit_ridge(make_treatment_design(x, t), y, degree=degree, l2=l2)
    n_obs = len(y)
    mu_1 = predict_ridge(model, make_treatment_design(x, np.ones(n_obs)))
    mu_0 = predict_ridge(model, make_treatment_design(x, np.zeros(n_obs)))
    return float(np.mean(mu_1 - mu_0)), mu_1, mu_0


def linear_regression_effect(y: np.ndarray, t: np.ndarray, x: np.ndarray) -> float:
    features = np.column_stack([np.asarray(t, dtype=float), _ensure_2d(x)])
    coef = fit_linear_model(features, y)
    return float(coef[1])


def dml_ate(
    x: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    degree_y: int = 2,
    degree_t: int = 2,
    l2_y: float = 1.0,
    l2_t: float = 1.0,
    n_splits: int = 4,
    seed: int = 0,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    features = _ensure_2d(x)
    treatment = np.asarray(t, dtype=float)
    outcome = np.asarray(y, dtype=float)
    n_obs = len(outcome)
    permutation = np.random.default_rng(seed).permutation(n_obs)
    folds = np.array_split(permutation, n_splits)

    mu_hat = np.zeros(n_obs)
    e_hat = np.zeros(n_obs)

    for fold in folds:
        mask = np.ones(n_obs, dtype=bool)
        mask[fold] = False

        y_model = fit_ridge(features[mask], outcome[mask], degree=degree_y, l2=l2_y)
        t_model = fit_ridge(features[mask], treatment[mask], degree=degree_t, l2=l2_t)

        mu_hat[fold] = predict_ridge(y_model, features[fold])
        e_hat[fold] = np.clip(predict_ridge(t_model, features[fold]), 0.05, 0.95)

    y_resid = outcome - mu_hat
    t_resid = treatment - e_hat
    theta = float(np.sum(t_resid * y_resid) / np.sum(t_resid**2))

    influence = t_resid * (y_resid - theta * t_resid)
    denom = np.mean(t_resid**2)
    variance = np.mean(influence**2) / (denom**2 * n_obs)
    se = float(np.sqrt(variance))
    return theta, se, mu_hat, e_hat


def fit_t_learner(x: np.ndarray, t: np.ndarray, y: np.ndarray, degree: int = 2, l2: float = 1.0) -> TLearner:
    features = _ensure_2d(x)
    treatment = np.asarray(t) == 1
    control = ~treatment
    treated_model = fit_ridge(features[treatment], np.asarray(y)[treatment], degree=degree, l2=l2)
    control_model = fit_ridge(features[control], np.asarray(y)[control], degree=degree, l2=l2)
    return TLearner(treated_model=treated_model, control_model=control_model)


def predict_cate(model: TLearner, x: np.ndarray) -> np.ndarray:
    features = _ensure_2d(x)
    mu_1 = predict_ridge(model.treated_model, features)
    mu_0 = predict_ridge(model.control_model, features)
    return mu_1 - mu_0


def two_stage_least_squares(
    y: np.ndarray,
    t: np.ndarray,
    z: np.ndarray,
    x: np.ndarray | None = None,
) -> tuple[float, float]:
    instrument = np.asarray(z, dtype=float).reshape(-1, 1)
    controls = np.empty((len(y), 0)) if x is None else _ensure_2d(x)
    first_stage_design = np.column_stack([instrument, controls])
    first_stage_coef = fit_linear_model(first_stage_design, t)
    t_hat = predict_linear_model(first_stage_coef, first_stage_design)

    second_stage_design = np.column_stack([t_hat, controls])
    second_stage_coef = fit_linear_model(second_stage_design, y)
    return float(second_stage_coef[1]), float(first_stage_coef[1])


def difference_in_differences(y: np.ndarray, group: np.ndarray, post: np.ndarray) -> float:
    outcome = np.asarray(y, dtype=float)
    treated = np.asarray(group) == 1
    after = np.asarray(post) == 1
    before = ~after

    treated_change = outcome[treated & after].mean() - outcome[treated & before].mean()
    control_change = outcome[~treated & after].mean() - outcome[~treated & before].mean()
    return float(treated_change - control_change)
