# Counterfactual Prediction & Uplift

A reproducible benchmark for estimating **average and heterogeneous treatment effects** from confounded observations. It combines explicit causal assumptions in DoWhy, an auditable cross-fitted doubly robust learner, EconML's causal forest, and a small PyTorch outcome network.

**Measured result:** across three fixed seeds, the two-head PyTorch model achieves test PEHE **0.318 ± 0.019**, compared with **0.545 ± 0.038** for a random-forest T-learner. Cross-fitting reduces the DR learner's mean test ATE Error from **0.047 to 0.032**, but **increases PEHE from 0.376 to 0.403**. The experiment does not confirm a cross-fitting-driven PEHE improvement of 0.45 → 0.31.

![PEHE and ATE Error on independent test data, including every seed](results/benchmark.png)

## Problem / Overview

For an individual, only the outcome under the treatment actually received is observed. An outcome predictor alone cannot establish what would have happened under the other treatment, especially when treatment assignment depends on the same covariates that affect outcomes.

This project estimates `tau(x) = E[Y(1) - Y(0) | X=x]` and its average over a held-out population. The main scenario is a **synthetic observational study with a binary treatment and continuous outcome**. Its true effects are known, so CATE predictions can be evaluated directly without treating observed outcome accuracy as causal accuracy. “Uplift” here means treatment-induced change in expected outcome; this is not a binary conversion or Qini benchmark.

Implemented capabilities:

- Six estimators evaluated on identical, independent train/test draws for every seed.
- A controlled DR ablation that changes nuisance fitting from in-sample to three-fold cross-fitting.
- Fold-local preprocessing, propensity clipping, and saved per-row nuisance predictions.
- DoWhy backdoor identification from an explicit graph; EconML CausalForestDML with honest trees and cross-fitted nuisances.
- CPU PyTorch training with fixed epochs and deterministic settings.
- Run-level metrics, seed summaries, diagnostic CSVs, and plots from one command.

## How It Works

```text
Known synthetic graph → DoWhy identifies the adjustment set
                                      │
Independent training sample (X, T, Y) ─┴─→ fit six estimators
                                                │
Independent test covariates X ───────────→ predict tau_hat(X)
                                                │
Evaluation-only true tau(X) ─────────────→ PEHE and ATE Error
```

DoWhy identifies `{x0, x1, x2}` as a sufficient backdoor adjustment set for the supplied graph. All fitted adjusted estimators receive the same six features, including outcome predictors and one irrelevant feature. Identification is a statement **conditional on the graph**, not evidence that real-world hidden confounding is absent. The graph and identified estimand are saved in [`results/graph.dot`](results/graph.dot) and [`results/identification.txt`](results/identification.txt). Passing a NetworkX graph avoids an external Graphviz installation.

### Estimators

| Method | Implementation and role |
|---|---|
| Naive difference | Training treated mean minus training control mean, repeated for every test individual; intentionally ignores confounding and heterogeneity |
| T-learner RF | Separate random-forest outcome regressions by treatment arm; effect is `m1(x) - m0(x)` |
| Two-head PyTorch | Shared 6 → 64 → 64 ReLU representation with two linear outcome outputs; loss uses only the factual output for each observed treatment |
| DR in-sample | Doubly robust pseudo-outcomes using nuisance predictions on their own fitting observations; explicit ablation, not the recommended cross-fitting procedure |
| DR cross-fit | Same nuisance/final model settings as DR in-sample; nuisance predictions come from disjoint fitting folds |
| CausalForestDML | EconML orthogonalized causal forest with three-fold nuisance fitting and honest tree splitting/estimation |

### Cross-fitting and the DR target

The nuisance functions are `m0(x) = E[Y | X=x, T=0]`, `m1(x) = E[Y | X=x, T=1]`, and `e(x) = P(T=1 | X=x)`. The DR pseudo-outcome is:

```text
psi = m1 - m0 + T*(Y - m1)/e - (1-T)*(Y - m0)/(1-e)
```

The final random forest regresses `psi` on `X`. Under the usual identification assumptions, correctly estimating either the outcome functions or the propensity can protect the population conditional estimating equation against misspecification of the other. That property is not a finite-sample accuracy guarantee; clipping and imperfect nuisance fits also matter.

For each of three shuffled, treatment-stratified folds, the cross-fitted variant fits both outcome models and the propensity pipeline on the other two folds, then predicts only the held-out rows. Every row gets exactly one nuisance prediction. The propensity scaler is fitted inside that fold. Probabilities are clipped to **[0.05, 0.95]** only when constructing the DR target.

The in-sample variant deliberately fits nuisances on all 3,000 training rows and predicts those same rows. **Both variants still use an untouched outer test sample.** The ablation tests nuisance observation reuse, not leakage of test labels. Cross-fitting uses fewer rows per nuisance fit; it can trade bias against variance and need not improve PEHE.

## Experimental Setup

For each observation, all six features are independent standard normal draws. With `sigmoid(z) = 1 / (1 + exp(-z))`, the data process is:

```text
e(X)   = 0.1 + 0.8*sigmoid(0.8*x0 - 0.6*x1 + 0.3*x2)
T      ~ Bernoulli(e(X))
mu0(X) = x0 + sin(x1) + 0.5*x2² + 0.5*x3*x4
tau(X) = 1 + 0.8*tanh(x0) + 0.5*x1 + 0.3*x2
Y(t)   = mu0(X) + t*tau(X) + epsilon,  epsilon ~ Normal(0, 1)
Y      = Y(T)
```

The disturbance is independent of treatment conditional on observed features and shared across the two potential outcomes. This gives an individual simulated effect equal to `tau(X)`. The population ATE is 1 by symmetry. True propensities lie strictly between 0.1 and 0.9, providing overlap; they are never supplied to estimators. `x5` is irrelevant. Training only uses `X, T, Y`; true effects and propensities are reserved for scoring and diagnostics.

| Setting | Fixed value |
|---|---|
| Seeds | 11, 22, 33; all are reported |
| Training / test size | 3,000 / 1,500 per seed |
| Test generation | Independent generator with seed `training_seed + 10000` |
| Outcome forests | 150 trees, minimum leaf size 5, no depth limit, one worker |
| DR final forest | 150 trees, minimum leaf size 20, no depth limit, one worker |
| Propensity estimator | Fold-local StandardScaler + LogisticRegression, `C=1`, `max_iter=1000` |
| Causal forest | 200 trees, minimum leaf size 10, `max_samples=0.45`, `honest=True`, `inference=False`, one worker |
| Neural training | 200 full-batch Adam updates, learning rate 0.003, weight decay 0.001, one CPU thread |
| Neural scaling | Feature means/SDs and outcome mean/SD fitted on training data only |

Forest seeds equal the experiment seed. Parameters are declared in `src/models.py`, `src/neural.py`, and `src/experiment.py` and exported to [`results/config.json`](results/config.json). No parameter tuning, early stopping, or best-seed selection was performed. The neural model has no cross-fitting; its result must not be attributed to that technique. EconML receives the same three-way split indices used by the custom DR learner.

## Evaluation and Results

**PEHE** here is root mean squared effect error, sometimes written `sqrt(PEHE)`:

```text
PEHE     = sqrt(mean_test((tau_hat(X) - tau(X))²))
ATE_hat  = mean_test(tau_hat(X))
ATE_true = mean_test(tau(X))
ATE Error = abs(ATE_hat - ATE_true)
```

The ATE target is the **finite test population's mean effect**, not exactly the theoretical population value of 1. Its values, rounded to three decimals, are **1.010, 1.003, and 1.037** for seeds 11, 22, and 33. Predictions use only test features; test outcomes and treatments are not used for fitting, selection, or these truth-based scores. This is a plug-in ATE from CATE predictions, not an AIPW ATE estimator or a confidence interval.

Each cell below is **mean ± sample standard deviation over three seeds**, computed on seed-level metrics. All metrics are in outcome units; lower error is better. The SD is descriptive and is not a confidence interval.

<!-- BEGIN GENERATED RESULTS -->
| Method | Test PEHE ↓ | Test ATE Error ↓ | Estimated test ATE |
|---|---:|---:|---:|
| Naive difference | 0.867 ± 0.040 | 0.373 ± 0.070 | 1.390 ± 0.053 |
| T-learner RF | 0.545 ± 0.038 | 0.070 ± 0.019 | 1.025 ± 0.070 |
| Two-head PyTorch | 0.318 ± 0.019 | 0.059 ± 0.034 | 1.018 ± 0.062 |
| DR in-sample | 0.376 ± 0.033 | 0.047 ± 0.037 | 1.004 ± 0.048 |
| DR cross-fit | 0.403 ± 0.026 | 0.032 ± 0.023 | 1.010 ± 0.027 |
| CausalForestDML | 0.336 ± 0.017 | 0.058 ± 0.040 | 1.006 ± 0.062 |

<!-- END GENERATED RESULTS -->

The complete values are in [`results/metrics.csv`](results/metrics.csv) and [`results/summary.csv`](results/summary.csv). Every test prediction is in [`results/predictions.csv`](results/predictions.csv), so the scores can be recomputed without retraining.

Interpretation:

- The unadjusted difference is a poor effect model: PEHE is 0.867 and ATE Error is 0.373. It ignores treatment selection and cannot express heterogeneity.
- The PyTorch model has the lowest mean PEHE (0.318), followed by CausalForestDML (0.336). Their three-seed spreads overlap; this does not establish superiority on other data processes.
- Within the DR ablation, cross-fitting lowers mean ATE Error from 0.047 to 0.032, and lowers that error in each seed. It raises PEHE from 0.376 to 0.403, also in each seed. Averaging error and predicting heterogeneous effects are different objectives; these runs do not establish a general bias reduction claim.
- In-sample nuisance fits can shrink residual corrections. Out-of-fold residuals are typically noisier and nuisances use fewer fitting rows. This is a plausible explanation for the DR tradeoff, not a separately isolated causal finding about the algorithm.
- Clipping affects zero or one of 3,000 rows per DR run. Estimated propensities and clipping fractions are published in [`results/diagnostics.csv`](results/diagnostics.csv). True overlap in the generator does not make fitted probabilities exact.

![Estimated versus true treatment effects for all six methods and all seeds](results/cate_predictions.png)

Each panel contains all 4,500 test rows across seeds, with shared axes covering all predictions. A correct average can hide heterogeneity errors: the unit tests include a constant predictor with zero ATE Error but nonzero PEHE. The causal forest's shrinkage at extreme effects is also visible.

The resume's **0.45 → 0.31** PEHE claim is not reproduced as a cross-fitting gain here. The published numbers are the measured values above, including the unfavorable DR PEHE comparison.

## Quickstart

Use **Python 3.12 on Windows or Linux (x86-64)**. The reference environment is Python 3.12.16, DoWhy 0.14, EconML 0.17.1, and PyTorch 2.15.0+cpu. Direct and transitive dependencies are pinned in [`requirements.txt`](requirements.txt); its extra package index supplies CPU-only PyTorch wheels. No dataset download, GPU, API credentials, or external Graphviz executable is required.

```bash
git clone https://github.com/skrxttyy/Counterfactual-Prediction-Uplift.git
cd Counterfactual-Prediction-Uplift
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux, or use this command on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then, from the repository root:

```bash
python -m pip install -r requirements.txt
python -m src.experiment
python -m pytest -q
```

If PowerShell blocks activation, replace `python` with `.\.venv\Scripts\python.exe` in those three commands. The first experiment import may take longer while numerical libraries initialize. The runner prints a result after each fitted method. It overwrites the generated `results/` files. To keep the reference outputs, use `python -m src.experiment --output another-results`.

## Usage

The minimal CATE workflow uses the observed training data and new covariates only:

```python
from src.data import generate_data
from src.models import DRLearner

train = generate_data(3000, seed=11)
test = generate_data(1500, seed=10011)
model = DRLearner(seed=11, crossfit=True).fit(train.x, train.t, train.y)
effects = model.effect(test.x)
print(effects[:5])
print("Estimated test ATE:", effects.mean())
```

For another observed dataset, supply finite numeric `X` with shape `(n, p)`, binary treatment `T` with both arms present, and continuous outcome `Y`, each of shape `(n,)`. Three-fold fitting requires at least three observations per arm. The supplied synthetic graph does not automatically justify causal identification for new data. PEHE requires known effect truth and usually cannot be directly measured in an observational dataset.

## Project Structure

```text
src/
    data.py          # Known synthetic observational data process
    models.py        # T-learner, DR learner, folds, and EconML forest
    neural.py        # Deterministic two-head PyTorch outcome model
    metrics.py       # Held-out root-PEHE and finite-population ATE Error
    experiment.py    # DoWhy identification, benchmark, CSVs, and plots
tests/
    test_crossfit.py
    test_metrics.py
    test_models.py
results/
requirements.txt
.github/workflows/tests.yml
```

Saved artifacts:

| File in `results/` | Contents |
|---|---|
| `metrics.csv`, `summary.csv` | 18 seed/method runs and 6 aggregate rows |
| `predictions.csv` | 27,000 held-out effects, including truth and method/seed identifiers |
| `nuisances.csv` | 18,000 training-row nuisance predictions, fold IDs, and DR targets for both DR variants |
| `folds.csv` | Fit/holdout sizes and overlap counts; zero for cross-fitting, 3,000 for the explicit in-sample ablation |
| `diagnostics.csv` | Estimated propensity range, error against simulation truth, clipping, and treated fraction |
| `config.json` | Sample sizes, seeds, model settings, and environment versions |
| `graph.dot`, `identification.txt` | Assumed DAG and DoWhy's identified estimand |
| `comparison.md` | Generated table embedded in this README |
| `benchmark.png`, `cate_predictions.png` | Error comparisons and individual effect predictions |

## Validation

Run `python -m pytest -q`. Tests use nuisance estimators that fail if a prediction contains one of their fitting rows, verify complete fold coverage and overlap rejection, check the DR formula and clipping, distinguish PEHE from ATE Error, and reject invalid inputs. Integration tests execute real EconML/DoWhy APIs and check PyTorch repeatability and training-only scaling. GitHub Actions runs the same suite on Python 3.12.

Re-running `python -m src.experiment` reproduces all 18 fits and saved scores. The seed lists and model settings are fixed before evaluation. Expect small numerical or rendering differences on different platforms or library builds; exact dependencies and CPU determinism reduce variation. If the experiment configuration changes, regenerate the table and revise the README narrative as well.

## Limitations

- This is one synthetic data process, three seeds, and a favorable observed-confounding/overlap setting. Results do not establish performance on real interventions or hidden confounding.
- No confidence intervals, hypothesis tests, policy-value estimates, or deployment decisions are produced. Small differences between methods are not significance claims.
- The benchmark holds the data and scoring fixed across all methods. Architectures differ, so it does not isolate one technique across every pair. The DR ablation isolates the fitting scheme but necessarily changes per-nuisance training sample size.
- The logistic propensity model only approximates the bounded-logistic generator, and the forests/neural model have finite-sample approximation error. Double robustness and cross-fitting do not remove these errors automatically.
- The neural model is a simple shared outcome network with factual MSE, not a balancing representation, randomized experiment, or proof of identifiable individual counterfactual outcomes.
- Cross-fitting prevents reuse of the same observation for its nuisance fit and prediction. It does not repair an incorrect graph, unobserved confounders, weak overlap, or test-set-based parameter tuning.
- CPU PyTorch wheels in the pinned environment target Windows/Linux; macOS users may need the matching standard PyTorch wheel and should record that environment change. The numerical dependencies make installation larger than the project source itself.

API references: [EconML CausalForestDML](https://www.pywhy.org/EconML/_autosummary/econml.dml.CausalForestDML.html), [DoWhy backdoor identification](https://www.pywhy.org/dowhy/main/user_guide/causal_tasks/estimating_causal_effects/identifying_causal_effect/backdoor.html).
