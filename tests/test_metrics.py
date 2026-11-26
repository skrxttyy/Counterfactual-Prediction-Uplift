import numpy as np
import pytest

from src.metrics import effect_metrics


def test_pehe_is_rmse_and_ate_error_can_hide_heterogeneity_error():
    metrics = effect_metrics(np.array([0., 2.]), np.array([1., 1.]))
    assert metrics == {"pehe": 1., "ate_true": 1., "ate_hat": 1., "ate_error": 0.}
    assert effect_metrics(np.array([0., 0.]), np.array([0., 2.]))["pehe"] == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize("truth,prediction", [([], []), ([1], [1, 2]), ([1], [np.nan]), ([[1]], [[1]])])
def test_invalid_effect_predictions_are_rejected(truth, prediction):
    with pytest.raises(ValueError):
        effect_metrics(truth, prediction)
