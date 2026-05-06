# agentic-causalml

Runnable Python examples for a two-day workshop on causality and causal machine learning.

The repo is designed to be lightweight and teaching-first:
- It uses synthetic data so the causal ground truth is known.
- It keeps dependencies minimal so the examples are easy to run.
- It focuses on intuition, workflow, and estimation choices rather than framework-specific APIs.

## Workshop map

### Day 1: Basics of Causality and Causal Machine Learning
- Introduction to causality and causal machine learning
- Basics of double machine learning
- Heterogeneous treatment effects
- Workflow and hands-on examples

### Day 2: Advanced Topics
- Overview of causal models and extensions
- Industry use-case session
- Sensitivity analysis
- Difference-in-differences
- Hands-on examples and outlook

## Repository structure

```text
agentic-causalml/
├── docs/
│   ├── concepts.md
│   └── running_the_examples.md
├── examples/
│   ├── day1_01_introduction.py
│   ├── day1_02_double_ml.py
│   ├── day1_03_heterogeneous_treatment_effects.py
│   ├── day1_04_workflow_and_hands_on.py
│   ├── day2_05_causal_models_and_extensions.py
│   ├── day2_06_industry_use_case.py
│   ├── day2_07_sensitivity_analysis.py
│   ├── day2_08_difference_in_differences.py
│   └── run_all.py
├── src/agentic_causalml/
│   ├── core.py
│   ├── reporting.py
│   └── simulate.py
├── tests/
│   └── test_smoke.py
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## What each example teaches

| Script | Topic | Focus |
| --- | --- | --- |
| `examples/day1_01_introduction.py` | Causality basics | Why association is not causation, and how confounding creates bias |
| `examples/day1_02_double_ml.py` | Double machine learning | Residualization, cross-fitting, and orthogonalized estimation |
| `examples/day1_03_heterogeneous_treatment_effects.py` | HTE | From average effects to subgroup and targeting decisions |
| `examples/day1_04_workflow_and_hands_on.py` | Workflow | Framing the estimand, choosing confounders, checking overlap, estimating effects |
| `examples/day2_05_causal_models_and_extensions.py` | Advanced models | When to move from backdoor adjustment to instrumental variables |
| `examples/day2_06_industry_use_case.py` | Industry use case | Turning treatment-effect estimates into targeting policy |
| `examples/day2_07_sensitivity_analysis.py` | Sensitivity analysis | How hidden confounding could change the conclusion |
| `examples/day2_08_difference_in_differences.py` | DiD | Estimating treatment effects from changes over time |

## Quick start

From the repository root:

```bash
python3 examples/run_all.py
```

Or run one example at a time:

```bash
python3 examples/day1_02_double_ml.py
python3 examples/day2_08_difference_in_differences.py
```

You can also run the smoke tests:

```bash
make smoke
```

## Notes on implementation choices

- The examples use `numpy` only.
- The estimators are intentionally compact and transparent.
- The goal is to make the logic inspectable for teaching, not to replace specialized libraries such as `econml`, `dowhy`, or `causalml`.

## Documentation

- Concept guide: [docs/concepts.md](docs/concepts.md)
- Run guide: [docs/running_the_examples.md](docs/running_the_examples.md)

## Good next extensions

- Swap the hand-built estimators for production libraries.
- Add notebooks and plots for lecture delivery.
- Add bootstrap confidence intervals and richer diagnostics.
- Add a small real-world dataset with a documented causal question.
