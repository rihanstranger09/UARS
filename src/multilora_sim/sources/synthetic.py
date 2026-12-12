"""Seeded synthetic multi-tenant request streams for the five benchmark regimes."""

from __future__ import annotations

import hashlib
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from numpy.random import Generator

from multilora_sim.core.config import SimulationConfig
from multilora_sim.core.enums import ScenarioType
from multilora_sim.core.models import InferenceRequest
from multilora_sim.sources.base import BaseWorkloadSource


class SyntheticWorkloadSource(BaseWorkloadSource):
    """Generate reproducible arrivals, adapter identities, and prompt/output lengths."""

    async def load(self, config: SimulationConfig) -> list[InferenceRequest]:
        return self.generate(config.request_count, config.scenario, config.seed, config)

    def generate(
        self,
        count: int,
        scenario: ScenarioType,
        seed: int,
        config: SimulationConfig | None = None,
    ) -> list[InferenceRequest]:
        """Generate one workload using only a local NumPy generator."""
        if count < 1:
            raise ValueError("count must be positive")
        rng = np.random.default_rng(seed)
        adapter_count = 100 if scenario == ScenarioType.TIGHT_VRAM_ADVERSARIAL else 10
        adapter_indices = self._adapter_indices(rng, count, scenario, adapter_count)
        if scenario == ScenarioType.HIGH_UNCERTAINTY_LONGTAIL:
            prompts = np.clip(rng.lognormal(mean=5.1, sigma=0.85, size=count), 16, 4096).astype(int)
            outputs = np.clip((rng.pareto(1.35, size=count) + 1.0) * 16.0, 4, 256).astype(int)
            uncertainties = np.clip(rng.beta(5.0, 1.8, size=count), 0.0, 1.0)
        elif scenario == ScenarioType.TIGHT_VRAM_ADVERSARIAL:
            prompts = rng.integers(256, 2049, size=count)
            outputs = rng.integers(16, 81, size=count)
            uncertainties = rng.uniform(0.2, 1.0, size=count)
        else:
            prompts = rng.integers(16, 257, size=count)
            outputs = rng.integers(8, 41, size=count)
            uncertainties = rng.uniform(0.02, 0.35, size=count)
        inter_arrivals = rng.exponential(2.0, size=count)
        arrivals = np.cumsum(inter_arrivals)
        if count:
            arrivals -= arrivals[0]
        requests: list[InferenceRequest] = []
        revision = config.base_model_revision if config else "base-v1"
        ttft_slo = config.slo_ttft_ms if config else 500.0
        tbt_slo = config.slo_tbt_ms if config else 100.0
        for index in range(count):
            adapter_index = int(adapter_indices[index])
            adapter_id = f"adapter-{adapter_index:02d}"
            # Reuse one prefix for some request pairs so isolation behavior is exercised.
            prefix_digest = hashlib.sha256(f"prompt-prefix-{index % 5}".encode()).hexdigest()
            initial_tier = (
                "cold"
                if scenario == ScenarioType.TIGHT_VRAM_ADVERSARIAL and adapter_index >= 10
                else "hbm"
            )
            requests.append(
                InferenceRequest(
                    id=uuid5(NAMESPACE_URL, f"multilora-sim:{seed}:{scenario.value}:{index}"),
                    metadata={"scenario": scenario.value},
                    adapter_id=adapter_id,
                    tenant_id=adapter_id,
                    base_model_revision=revision,
                    prefix_token_hash=prefix_digest,
                    prompt_tokens=int(prompts[index]),
                    actual_output_tokens=int(outputs[index]),
                    arrival_time_ms=float(arrivals[index]),
                    uncertainty_q=float(uncertainties[index]),
                    slo_ttft_ms=ttft_slo,
                    slo_tbt_ms=tbt_slo,
                    adapter_initial_tier=initial_tier,
                    ideal_service_ms=max(1.0, float(prompts[index] + outputs[index]) / 1000.0),
                )
            )
        return requests

    @staticmethod
    def _adapter_indices(
        rng: Generator, count: int, scenario: ScenarioType, adapter_count: int
    ) -> np.ndarray:
        if scenario == ScenarioType.SKEWED_ZIPF:
            return np.minimum(rng.zipf(1.55, size=count) - 1, adapter_count - 1)
        if scenario == ScenarioType.ABRUPT_SHIFT:
            adapter_indices = np.empty(count, dtype=int)
            split = count // 2
            adapter_indices[:split] = rng.choice(3, size=split, p=[0.60, 0.25, 0.15])
            adapter_indices[split:] = rng.choice(3, size=count - split, p=[0.10, 0.80, 0.10])
            return adapter_indices
        if scenario == ScenarioType.TIGHT_VRAM_ADVERSARIAL:
            return rng.integers(0, adapter_count, size=count)
        return rng.integers(0, adapter_count, size=count)
