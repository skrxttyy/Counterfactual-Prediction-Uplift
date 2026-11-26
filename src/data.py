"""Independent training/test samples with hidden evaluation-only causal truth."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


FEATURES = [f"x{i}" for i in range(6)]


@dataclass
class Sample:
    x: np.ndarray
    t: np.ndarray
    y: np.ndarray
    tau: np.ndarray
    propensity: np.ndarray


def generate_data(n, seed):
    """Only (x, t, y) are passed to estimators; tau/e are diagnostic truth.

    Y(t) = mu0(X) + t*tau(X) + epsilon, with the same individual disturbance
    under both interventions. Hence the simulated individual effect is tau(X).
    E[epsilon|X,T]=0 and treatment is assigned using observed X only.
    """
    if n < 20:
        raise ValueError("at least 20 observations are required")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    propensity = 0.1 + 0.8 * expit(0.8 * x[:, 0] - 0.6 * x[:, 1] + 0.3 * x[:, 2])
    t = rng.binomial(1, propensity)
    mu0 = x[:, 0] + np.sin(x[:, 1]) + 0.5 * x[:, 2] ** 2 + 0.5 * x[:, 3] * x[:, 4]
    tau = 1 + 0.8 * np.tanh(x[:, 0]) + 0.5 * x[:, 1] + 0.3 * x[:, 2]
    y = mu0 + t * tau + rng.normal(size=n)
    return Sample(x, t, y, tau, propensity)
