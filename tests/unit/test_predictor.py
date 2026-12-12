from __future__ import annotations

from multilora_sim.predictor.mllp import MLLPPredictor


def test_mllp_uses_five_quantile_buckets_and_bounded_uncertainty() -> None:
    predictor = MLLPPredictor()
    predictor.fit(list(range(1, 101)))
    assert len(predictor.bucket_edges) == 6
    for token_count in (1, 25, 50, 75, 99, 120):
        predicted, bucket, uncertainty = predictor.predict(token_count)
        assert predicted >= 1
        assert 0 <= bucket <= 4
        assert 0.0 <= uncertainty <= 1.0
    assert predictor.predict(120)[1] == 4


def test_unfitted_predictor_uses_safe_quantile_prior() -> None:
    predictor = MLLPPredictor()
    predicted, bucket, uncertainty = predictor.predict(7)
    assert predicted > 0 and bucket == 0 and uncertainty >= 0.0


def test_predictor_rejects_invalid_training_and_queries() -> None:
    import pytest

    predictor = MLLPPredictor()
    with pytest.raises(ValueError):
        predictor.fit([])
    with pytest.raises(ValueError):
        predictor.fit([1, 0, 2])
    with pytest.raises(ValueError):
        predictor.predict(-1)
