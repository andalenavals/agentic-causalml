# Running the Examples

This repo is designed so each example can be run directly from the repository root with `python3`.

## Requirements

- Python 3.11 or newer
- `numpy`

Install the dependency with:

```bash
pip install -r requirements.txt
```

If you prefer an editable install:

```bash
pip install -e .
```

## Fastest way to run everything

```bash
python3 examples/run_all.py
```

Or:

```bash
make run-all
```

## Run examples one by one

### Day 1

```bash
python3 examples/day1_01_introduction.py
python3 examples/day1_02_double_ml.py
python3 examples/day1_03_heterogeneous_treatment_effects.py
python3 examples/day1_04_workflow_and_hands_on.py
```

### Day 2

```bash
python3 examples/day2_05_causal_models_and_extensions.py
python3 examples/day2_06_industry_use_case.py
python3 examples/day2_07_sensitivity_analysis.py
python3 examples/day2_08_difference_in_differences.py
```

## What to expect from each script

### `day1_01_introduction.py`

Expected output:
- the true average treatment effect from the simulation
- a biased naive comparison
- an adjusted estimate
- a randomized benchmark

Use it to explain:
- why confounding creates bias
- why randomized comparisons are cleaner
- why adjustment is needed in observational data

### `day1_02_double_ml.py`

Expected output:
- true ATE
- naive estimate
- g-formula estimate
- DML estimate and approximate standard error

Use it to explain:
- nuisance models
- residualization
- orthogonalization
- cross-fitting

### `day1_03_heterogeneous_treatment_effects.py`

Expected output:
- overall true and estimated effects
- subgroup effects
- a simple targeting-policy comparison

Use it to explain:
- CATEs
- segment-level uplift
- policy value vs. blanket treatment

### `day1_04_workflow_and_hands_on.py`

Expected output:
- a workflow-oriented narrative
- overlap diagnostics
- a DML estimate for a marketing problem

Use it to explain:
- how causal projects are framed in practice
- why diagnostics matter before interpreting estimates

### `day2_05_causal_models_and_extensions.py`

Expected output:
- true effect
- biased OLS estimate
- IV estimate
- first-stage strength

Use it to explain:
- why backdoor adjustment can fail
- when to consider a different identification strategy
- the intuition behind 2SLS

### `day2_06_industry_use_case.py`

Expected output:
- expected uplift
- expected net value under different targeting policies
- subgroup summaries

Use it to explain:
- the move from estimation to business action
- treatment cost awareness
- segment prioritization

### `day2_07_sensitivity_analysis.py`

Expected output:
- true effect
- biased estimate without the hidden confounder
- a grid of adjusted effects under different hidden-bias scenarios

Use it to explain:
- robustness checks
- tipping-point logic
- how much hidden bias would be needed to change the story

### `day2_08_difference_in_differences.py`

Expected output:
- naive post-treatment gap
- DiD estimate
- simple pre-trend diagnostics

Use it to explain:
- why changes over time matter
- the parallel-trends assumption
- how DiD differs from a simple treated-vs-control comparison

## Running the smoke tests

```bash
make smoke
```

This executes every example and confirms that each one returns a result dictionary.

## Suggested teaching order

For a workshop, a good sequence is:
1. `day1_01_introduction.py`
2. `day1_02_double_ml.py`
3. `day1_03_heterogeneous_treatment_effects.py`
4. `day1_04_workflow_and_hands_on.py`
5. `day2_05_causal_models_and_extensions.py`
6. `day2_06_industry_use_case.py`
7. `day2_07_sensitivity_analysis.py`
8. `day2_08_difference_in_differences.py`

That order goes from intuition, to estimation, to policy, to more advanced designs.
