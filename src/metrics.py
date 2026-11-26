"""Metrics target the finite held-out population, never training outcomes."""

import numpy as np


def effect_metrics(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.ndim != 1 or prediction.shape != truth.shape or not len(truth):
        raise ValueError("truth/prediction must be nonempty aligned 1-D arrays")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("effects must be finite")
    return {"pehe": float(np.sqrt(np.mean((prediction - truth) ** 2))),
            "ate_true": float(truth.mean()), "ate_hat": float(prediction.mean()),
            "ate_error": float(abs(prediction.mean() - truth.mean()))}
