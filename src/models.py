"""Small sklearn-based learners and explicit, auditable nuisance cross-fitting."""

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FOREST_PARAMS = {"n_estimators": 150, "min_samples_leaf": 5, "n_jobs": 1}
FINAL_PARAMS = {"n_estimators": 150, "min_samples_leaf": 20, "n_jobs": 1}
N_FOLDS = 3
CLIP = 0.05


def validate_training(x, t, y):
    x, t, y = np.asarray(x), np.asarray(t), np.asarray(y)
    if x.ndim != 2 or t.shape != (len(x),) or y.shape != (len(x),):
        raise ValueError("expected X=(n,p), T=(n,), Y=(n,)")
    if not all(np.isfinite(a).all() for a in (x, t, y)):
        raise ValueError("training data must be finite")
    if set(np.unique(t)) != {0, 1}:
        raise ValueError("both binary treatment arms are required")
    return x, t, y


def make_splits(t, seed):
    if np.bincount(np.asarray(t, dtype=int), minlength=2).min() < N_FOLDS:
        raise ValueError("each treatment arm needs at least three observations")
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
                .split(np.zeros(len(t)), t))


def outcome_model(seed):
    return RandomForestRegressor(**FOREST_PARAMS, random_state=seed)


def propensity_model():
    # Scaling is learned within each fitting fold, never on held-out/test rows.
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1_000))


class TLearner:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, x, t, y):
        x, t, y = validate_training(x, t, y)
        self.models = [outcome_model(self.seed).fit(x[t == arm], y[t == arm]) for arm in (0, 1)]
        return self

    def effect(self, x):
        return self.models[1].predict(x) - self.models[0].predict(x)


def crossfit_nuisances(x, t, y, splits, *, outcome=None, propensity=None):
    """Predict m0, m1, e only on the complement of each nuisance fit.

    A deliberate in-sample ablation may pass [(all_rows, all_rows)]. All other
    splits must be disjoint. Exactly one prediction per row is mandatory.
    """
    x, t, y = validate_training(x, t, y)
    m0, m1, e = (np.full(len(y), np.nan) for _ in range(3))
    fold_id, count = np.full(len(y), -1), np.zeros(len(y), dtype=int)
    audit = []
    for fold, (fit, holdout) in enumerate(splits):
        fit, holdout = np.asarray(fit), np.asarray(holdout)
        overlap = len(np.intersect1d(fit, holdout))
        in_sample = len(splits) == 1 and np.array_equal(fit, np.arange(len(y))) and np.array_equal(fit, holdout)
        if overlap and not in_sample:
            raise ValueError("cross-fitting fold contains overlapping fit/holdout rows")
        if not len(fit) or not len(holdout) or set(np.unique(t[fit])) != {0, 1}:
            raise ValueError("each fold must contain both treatment arms and holdout rows")
        regressor = outcome if outcome is not None else outcome_model(0)
        classifier = propensity if propensity is not None else propensity_model()
        m0[holdout] = clone(regressor).fit(x[fit][t[fit] == 0], y[fit][t[fit] == 0]).predict(x[holdout])
        m1[holdout] = clone(regressor).fit(x[fit][t[fit] == 1], y[fit][t[fit] == 1]).predict(x[holdout])
        e[holdout] = clone(classifier).fit(x[fit], t[fit]).predict_proba(x[holdout])[:, 1]
        fold_id[holdout] = fold
        count[holdout] += 1
        audit.append({"fold": fold, "n_fit": len(fit), "n_holdout": len(holdout),
                      "overlap": overlap})
    if not np.all(count == 1):
        raise ValueError("every training row must receive exactly one nuisance prediction")
    return m0, m1, e, fold_id, audit


def dr_target(y, t, m0, m1, propensity):
    e = np.clip(propensity, CLIP, 1 - CLIP)
    return m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)


class DRLearner:
    def __init__(self, seed, crossfit=True):
        self.seed, self.crossfit = seed, crossfit

    def fit(self, x, t, y):
        x, t, y = validate_training(x, t, y)
        rows = np.arange(len(y))
        splits = make_splits(t, self.seed) if self.crossfit else [(rows, rows)]
        self.m0, self.m1, self.e, self.fold_id, self.audit = crossfit_nuisances(
            x, t, y, splits, outcome=outcome_model(self.seed))
        self.target = dr_target(y, t, self.m0, self.m1, self.e)
        self.final = RandomForestRegressor(**FINAL_PARAMS, random_state=self.seed).fit(x, self.target)
        return self

    def effect(self, x):
        return self.final.predict(x)


def fit_causal_forest(x, t, y, seed):
    # Lazy import keeps lightweight unit tests independent of EconML startup.
    from econml.dml import CausalForestDML

    validate_training(x, t, y)
    model = CausalForestDML(model_y=outcome_model(seed), model_t=propensity_model(),
                            discrete_treatment=True, cv=make_splits(t, seed),
                            n_estimators=200, min_samples_leaf=10, max_samples=0.45,
                            honest=True, inference=False, n_jobs=1, random_state=seed)
    return model.fit(y, t, X=x)
