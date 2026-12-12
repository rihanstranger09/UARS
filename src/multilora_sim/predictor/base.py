"""Abstract output-length prediction interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseLengthPredictor(ABC):
    """Predict a likely output length, quantile bucket, and normalized uncertainty."""

    @abstractmethod
    def fit(self, observed_lengths: list[int]) -> None:
        """Fit quantile boundaries from past request outcomes."""

    @abstractmethod
    def predict(self, prompt_tokens: int, adapter_id: str | None = None) -> tuple[int, int, float]:
        """Return `(predicted_tokens, bucket_id, uncertainty_q)` for a request."""
