import numpy as np
import pytest

from src.data import generate_data
from src.experiment import identify
from src.models import DRLearner, TLearner, fit_causal_forest
from src.neural import TwoHeadNet


def test_generator_is_repeatable_and_test_draws_are_independent():
    train = generate_data(100, 11)
    repeat = generate_data(100, 11)
    test = generate_data(100, 10_011)
    np.testing.assert_array_equal(train.x, repeat.x)
    np.testing.assert_array_equal(train.y, repeat.y)
    assert not np.array_equal(train.x, test.x)
    assert np.all((train.propensity > 0.1) & (train.propensity < 0.9))
    x = train.x
    np.testing.assert_allclose(train.tau, 1 + 0.8 * np.tanh(x[:, 0]) + 0.5*x[:, 1] + 0.3*x[:, 2])


def test_both_dr_modes_fit_observed_data_and_return_finite_unseen_effects():
    train, test = generate_data(120, 11), generate_data(40, 10_011)
    for crossfit in (True, False):
        model = DRLearner(11, crossfit=crossfit).fit(train.x, train.t, train.y)
        effect = model.effect(test.x)
        assert effect.shape == (40,) and np.isfinite(effect).all()
        assert all(r["overlap"] == (0 if crossfit else 120) for r in model.audit)
    with pytest.raises(ValueError, match="both binary"):
        TLearner(11).fit(train.x, np.ones(120), train.y)


def test_pytorch_is_repeatable_and_scaling_uses_only_training_data():
    train, test = generate_data(80, 11), generate_data(40, 10_011)
    first = TwoHeadNet(11, epochs=10).fit(train.x, train.t, train.y)
    second = TwoHeadNet(11, epochs=10).fit(train.x, train.t, train.y)
    np.testing.assert_array_equal(first.effect(test.x), second.effect(test.x))
    np.testing.assert_allclose(first.scaler.mean_, train.x.mean(axis=0))
    assert first.y_mean == train.y.mean()


def test_econml_api_and_dowhy_backdoor_identification():
    train, test = generate_data(180, 11), generate_data(40, 10_011)
    model = fit_causal_forest(train.x, train.t, train.y, 11)
    effect = model.effect(test.x)
    assert effect.shape == (40,) and np.isfinite(effect).all()
    graph, description = identify(train)
    assert "T -> Y" in graph
    assert "Adjustment set: x0, x1, x2" in description
