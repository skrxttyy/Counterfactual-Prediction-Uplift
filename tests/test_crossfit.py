import numpy as np
import pytest
from sklearn.base import BaseEstimator

from src.models import crossfit_nuisances, dr_target, make_splits


class DisjointRegressor(BaseEstimator):
    def fit(self, x, y):
        self.fit_ids = set(x[:, 0])
        return self

    def predict(self, x):
        assert self.fit_ids.isdisjoint(x[:, 0]), "own training row used for nuisance prediction"
        return np.zeros(len(x))


class DisjointClassifier(BaseEstimator):
    def fit(self, x, y):
        self.fit_ids = set(x[:, 0])
        return self

    def predict_proba(self, x):
        assert self.fit_ids.isdisjoint(x[:, 0]), "own training row used for propensity prediction"
        return np.full((len(x), 2), 0.5)


def test_every_crossfit_prediction_excludes_its_row():
    x = np.column_stack([np.arange(60), np.ones(60)])
    t, y = np.arange(60) % 2, np.sin(np.arange(60))
    m0, m1, e, fold, audit = crossfit_nuisances(
        x, t, y, make_splits(t, 11), outcome=DisjointRegressor(), propensity=DisjointClassifier())
    assert np.all(np.isfinite(m0 + m1 + e))
    assert set(fold) == {0, 1, 2}
    assert sum(r["n_holdout"] for r in audit) == len(x)
    assert all(r["overlap"] == 0 and r["n_fit"] == 40 for r in audit)


def test_overlap_and_missing_coverage_are_rejected():
    x = np.column_stack([np.arange(60), np.ones(60)])
    t, y = np.arange(60) % 2, np.zeros(60)
    with pytest.raises(ValueError, match="overlapping"):
        crossfit_nuisances(x, t, y, [(np.arange(40), np.arange(20, 60))])
    with pytest.raises(ValueError, match="exactly one"):
        crossfit_nuisances(x, t, y, make_splits(t, 11)[:1],
                           outcome=DisjointRegressor(), propensity=DisjointClassifier())


def test_dr_target_uses_both_arms_and_clips_extreme_weights():
    y, t = np.array([2., 4.]), np.array([0, 1])
    m0, m1 = np.ones(2), np.full(2, 3.)
    np.testing.assert_allclose(dr_target(y, t, m0, m1, np.full(2, 0.5)), [0, 4])
    np.testing.assert_allclose(dr_target(y, t, m0, m1, np.array([1., 0.])), [-18, 22])
