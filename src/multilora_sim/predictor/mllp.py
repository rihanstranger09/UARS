"""MLLP-inspired five-bucket quantile predictor."""

from __future__ import annotations

import numpy as np

from multilora_sim.predictor.base import BaseLengthPredictor


class MLLPPredictor(BaseLengthPredictor):
    """Empirical K=5 quantile buckets: p25, p50, p75, and p99 boundaries."""

    def __init__(self) -> None:
        self._observations = np.array([], dtype=float)
        self._edges = np.array([0.0, 8.0, 16.0, 24.0, 64.0, np.inf], dtype=float)
        self._estimates = np.array([8.0, 16.0, 24.0, 48.0, 64.0], dtype=float)

    @property
    def bucket_edges(self) -> tuple[float, ...]:
        """Return the lower edge, four quantiles, and open-ended tail edge."""
        return tuple(float(value) for value in self._edges)

    def fit(self, observed_lengths: list[int]) -> None:
        if not observed_lengths or any(length <= 0 for length in observed_lengths):
            raise ValueError("observed_lengths must contain positive token counts")
        observations = np.asarray(observed_lengths, dtype=float)
        self._observations = observations
        quantiles = np.quantile(observations, [0.25, 0.50, 0.75, 0.99])
        self._edges = np.array([0.0, *quantiles.tolist(), np.inf], dtype=float)
        estimates: list[float] = []
        for bucket in range(5):
            lower = self._edges[bucket]
            upper = self._edges[bucket + 1]
            if bucket == 4:
                members = observations[observations >= lower]
            else:
                members = observations[(observations >= lower) & (observations < upper)]
            estimates.append(float(np.median(members)) if members.size else max(1.0, float(lower)))
        self._estimates = np.asarray(estimates, dtype=float)

    def predict(self, prompt_tokens: int, adapter_id: str | None = None) -> tuple[int, int, float]:
        if prompt_tokens < 0:
            raise ValueError("prompt_tokens cannot be negative")
        bucket = int(np.searchsorted(self._edges[1:-1], float(prompt_tokens), side="right"))
        bucket = min(bucket, 4)
        estimate = max(1, int(round(float(self._estimates[bucket]))))
        uncertainty = (bucket + 1) / 5.0
        return estimate, bucket, uncertainty
