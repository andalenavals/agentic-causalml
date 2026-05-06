# Concepts Behind the Examples

This note explains the ideas behind each example in the repository. The examples are deliberately small and transparent so the logic is easy to inspect.

## 1. Causality vs. prediction

Predictive machine learning asks:
- What outcome should we expect for this unit?

Causal machine learning asks:
- What would happen to this same unit under different interventions?

The gap matters because observational data mixes together:
- the effect of treatment
- pre-existing differences between treated and untreated units

That is why causal work always starts with assumptions, design, and identification, not only with model fit.

## 2. Potential outcomes and treatment effects

For each unit, imagine two possible outcomes:
- `Y(1)`: outcome if treated
- `Y(0)`: outcome if not treated

The individual treatment effect is:

```text
tau_i = Y_i(1) - Y_i(0)
```

The core problem of causal inference is that we only observe one of those two outcomes for each unit.

Common estimands:
- ATE: average treatment effect
- ATT: average treatment effect on the treated
- CATE: conditional average treatment effect, such as effect within a subgroup or for a feature profile

## 3. Confounding and backdoor adjustment

A confounder is a variable that affects both treatment assignment and the outcome. If we ignore it, a simple comparison of treated and untreated units mixes causal impact with selection bias.

Backdoor adjustment works when:
- all important confounders are observed
- there is overlap, meaning similar units exist in both treatment states

In `day1_01_introduction.py`, the naive difference in means is biased because treatment is more likely for units with certain covariate values. The adjusted estimate moves back toward the true effect because it conditions on those covariates.

## 4. Double machine learning

Double machine learning is useful when the treatment and outcome models are too flexible to specify by hand.

The high-level recipe is:
1. Estimate `E[Y | X]`, the outcome model.
2. Estimate `E[T | X]`, the treatment model or propensity score.
3. Residualize both the outcome and treatment.
4. Regress residualized outcome on residualized treatment.

Why it helps:
- nuisance models can be learned flexibly
- orthogonalization makes the final effect estimate less sensitive to small nuisance-model errors
- cross-fitting helps reduce overfitting bias

The `day1_02_double_ml.py` script uses ridge-style nonlinear nuisance models built from polynomial features, then estimates the treatment effect on the residuals.

## 5. Heterogeneous treatment effects

Many interventions do not work equally well for everyone. Average effects can hide:
- strong positive effects in one subgroup
- zero or negative effects in another

Heterogeneous treatment effect modeling asks how the effect varies with covariates:

```text
tau(x) = E[Y(1) - Y(0) | X = x]
```

This matters because the real decision is often not:
- should we treat everyone?

It is:
- whom should we treat?

In `day1_03_heterogeneous_treatment_effects.py`, a simple T-learner estimates separate outcome models for treated and untreated units, then differences those predictions to get CATEs.

## 6. Causal workflow

A causal workflow is more disciplined than fitting a single model.

A useful checklist is:
1. Define the intervention and the decision you care about.
2. Define the estimand.
3. Write down the confounding story.
4. Check overlap and support.
5. Choose an estimator consistent with the design and assumptions.
6. Stress-test the result with diagnostics or sensitivity analysis.
7. Translate the estimate into an action.

`day1_04_workflow_and_hands_on.py` follows this pattern in a marketing-uplift setting.

## 7. Beyond backdoor adjustment: instrumental variables

Sometimes observed covariates are not enough. If hidden confounding remains, regression adjustment stays biased.

An instrumental variable helps when it:
- shifts treatment
- affects the outcome only through treatment
- is as-good-as random with respect to the hidden confounders

Two-stage least squares uses the instrument to isolate exogenous treatment variation:
1. Predict treatment from the instrument and controls.
2. Regress the outcome on predicted treatment and controls.

`day2_05_causal_models_and_extensions.py` shows a case where OLS stays biased but IV recovers the causal effect more closely.

## 8. Industry use cases and policy learning

In industry settings, causal estimates are often inputs to decisions:
- which customers should get a retention offer
- which patients should receive outreach
- which users should see a new feature

This is where treatment heterogeneity becomes operational:
- estimate uplift
- compare uplift to intervention cost
- target units where expected benefit exceeds cost

`day2_06_industry_use_case.py` demonstrates this using a retention-style scenario.

## 9. Sensitivity analysis

Even after careful adjustment, we may worry that an unobserved confounder remains.

Sensitivity analysis asks:
- how strong would that hidden confounder need to be to change the conclusion?

There are many formal frameworks, but the example in this repo uses a simple teaching device:
- `delta`: how much more common the hidden confounder is in treated units
- `gamma`: how much the hidden confounder shifts the outcome

The product `delta * gamma` acts like a rough bias term. This is not a substitute for a formal sensitivity package, but it makes the idea concrete very quickly.

## 10. Difference-in-differences

Difference-in-differences is useful when treatment happens over time and we have treated and control groups.

It compares:
- the before-after change in the treated group
- minus the before-after change in the control group

The identifying assumption is parallel trends:
- absent treatment, the groups would have evolved similarly over time

`day2_08_difference_in_differences.py` shows how DiD removes stable group-level differences that would bias a simple post-treatment comparison.

## 11. What these examples are and are not

These scripts are:
- compact teaching examples
- fully runnable
- transparent enough to inspect line by line

They are not:
- production estimators
- substitutes for careful design review
- replacements for specialized libraries when you need robust inference, plotting, or diagnostics

That tradeoff is intentional. The repo is meant to make the mechanics and intuition easy to teach.
