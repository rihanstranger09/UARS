# multilora-sim

A deterministic, lightweight simulator and benchmark suite for multi-tenant Multi-LoRA
serving policies, unified GPU-memory paging, and UARS scheduling.

> **Simulation, not inference.** This project models request scheduling and GPU latency;
> it does not load models or execute kernels. The core has no PyTorch, Transformers,
> PEFT, vLLM, or CUDA dependency. Latencies and throughput are model outputs, not GPU
> measurements or production performance claims.

## What is included

- A seeded, NumPy-based discrete-event simulator with continuous batching and chunked
  prefill; five reproducible synthetic workload regimes and validated CSV/JSONL traces.
- A shared HBM page pool for KV and LoRA adapters, bounded CPU/cold backing tiers,
  shift-aware eviction, and tenant/revision-isolated prefix caching.
- FCFS, Adapter-First, VTC, UARS, and **MeSSApproxScheduler**. The latter is a greedy
  Unified-Paging approximation—not an exact M-LoRA/MeSS reproduction.
- Provenance-tagged latency, transfer, recovery, memory, drift, fairness, and SLO models;
  benchmark matrices, ablations, CSV/JSONL/JSON/Markdown exports, and optional charts.
- A Typer CLI, reference RTX 4090/A100 configs, an environment bootstrapper, and CI gates.

## Quick start

Python 3.11 or newer is required. Use an isolated environment (especially on systems
that enforce externally managed Python packages):

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,viz]"
python scripts/init_env.py --check
```

`viz` installs optional Matplotlib charts. The runtime remains pure Python/NumPy plus
lightweight schema, YAML, and CLI libraries; no GPU stack is installed.

## CLI

```bash
multilora-sim --help

# Validate a single-run config or the 5 x 5 x 1,000 benchmark matrix
multilora-sim validate-config configs/llama3_8b_rtx4090.yaml
multilora-sim validate-config configs/benchmark_matrix.yaml

# One run; exports request CSV/JSONL and summary JSON/Markdown
multilora-sim run --config configs/llama3_8b_rtx4090.yaml --output-dir artifacts/runs

# Default benchmark: 5 policies x 5 scenarios x 1,000 requests per scenario
multilora-sim benchmark --config configs/benchmark_matrix.yaml
# Fast smoke run or chart-free run
multilora-sim benchmark --config configs/benchmark_matrix.yaml \
  --requests-per-scenario 20 --no-charts

# Train-seed weight selection plus train/unseen-seed component ablations
multilora-sim ablate --config configs/llama3_8b_rtx4090.yaml \
  --requests-per-scenario 200
multilora-sim report --input artifacts/benchmark_results/summary.json
```

Benchmark and run outputs are written under `artifacts/`, which is intentionally
ignored by Git. Benchmark outputs include `benchmark.csv`, `benchmark.jsonl`,
`summary.json`, `report.md`, and (when Matplotlib is installed) five PNG charts.
Ablations export corresponding `ablation.*` files.

### File-based workloads

`TraceFileSource` supports CSV and newline-delimited JSON (`.jsonl`/`.ndjson`). Required
fields are `adapter_id`, `prompt_tokens`, and `output_tokens`. Optional fields are
`arrival_time_ms`, `tenant_id`, `base_model_revision`, `prefix_token_hash`, and
`uncertainty_q`. Each row is validated at the boundary. For example, inject a trace
loader into the async bot:

```python
import asyncio

from multilora_sim import (
    MultiLoRASimBot,
    SimulationConfig,
    TraceFileSource,
    UnifiedWorkloadLoader,
)

async def main() -> None:
    config = SimulationConfig(request_count=1_000)
    loader = UnifiedWorkloadLoader([TraceFileSource("trace.jsonl")], max_concurrency=2)
    async with MultiLoRASimBot(config, loader=loader) as bot:
        run = await bot.run()
        print(run.metrics["p95_ttft_ms"])

asyncio.run(main())
```

## Workloads and policies

Every workload uses a local `numpy.random.Generator` with a configured seed. Synthetic
arrivals are exponentially spaced (mean 2 ms). The default matrix is seed 42 and
contains:

| Scenario | Traffic shape |
|:--|:--|
| `steady_uniform` | Uniform adapter selection across 10 adapters. |
| `skewed_zipf` | Zipf-skewed adapter selection (exponent 1.55). |
| `abrupt_shift` | Adapter mix shifts from 60/25/15 to 10/80/10 halfway through the trace. |
| `high_uncertainty_longtail` | Log-normal prompts, Pareto-tailed outputs, and high uncertainty. |
| `tight_vram_adversarial` | 100 adapters, larger prompts/outputs, and constrained HBM. |

The benchmark reuses the same generated trace for all five policies in a scenario,
which makes each policy comparison paired and deterministic. Policies are:

- **FCFS** — arrival-order baseline.
- **Adapter-First** — favors an adapter already resident in HBM; can trade fairness for
  cache reuse.
- **VTC** — tenant virtual-token service accounting with optional positive weights.
- **MeSSApproxScheduler** — greedy resident-adapter/normalized-footprint ordering. It
  does not implement unpublished closed-form MeSS integer-program constraints.
- **UARS** — SLO urgency and superlinear aging balanced with adapter residency, memory
  pressure, uncertainty, and drift response.

## Model and numerical anchors

### Memory arithmetic and conservation

Memory is accounted in binary units (`1 MiB = 2^20 bytes`, `1 GiB = 2^30 bytes`). For a
model with `L` layers, `H_KV` KV heads, head dimension `D`, and `b` bytes per element:

```text
KV_bytes_per_token = 2 * L * H_KV * D * b
usable_pool_MiB = (total_VRAM_GiB * gpu_memory_utilization - base_weights_GiB) * 1024
```

For adapter rank `r`, hidden width `H`, intermediate width `I`, and a full seven-projection
LoRA scope, the implementation calculates:

```text
attention_params_per_rank_layer = 2*(H + H) + 2*(H + H_KV*D)
mlp_params_per_rank_layer       = 3*(H + I)
adapter_MiB = (r * L * b * params_per_rank_layer) / 2^20
```

Locked architecture checks (FP16/BF16, rank 16 unless noted):

| Model | KV per token | Attention-only adapter | All-projection adapter | All-projection rank 64 |
|:--|--:|--:|--:|--:|
| Llama 2 7B | 512 KiB | 32 MiB | 76.25 MiB | 305 MiB |
| Llama 3 8B | 128 KiB | 26 MiB | 80 MiB | 320 MiB |
| Qwen 2.5 7B | 56 KiB | 19.25 MiB | 77 MiB | 308 MiB |

For the default Llama 3 8B / RTX 4090 profile, the analytical pool is
`(24 * 0.90 - 15.2) GiB = 6.4 GiB = 6553.6 MiB`. With 16-token KV pages, one page is
2 MiB and the derived pool contains 3,276 whole pages. The invariant is always
`used_kv_pages + used_adapter_pages + free_pages == total_pages`.

Prefix KV entries use the full composite key
`(adapter_id, base_model_revision, prefix_hash)`; matching token prefixes across tenants
or base-model revisions do not share state.

### Latency, recovery, and provenance

The latency model combines chunked-prefill work, an HBM-bandwidth decode floor, active KV
reads, distinct-adapter SGMV overhead, and tier-specific adapter transfer. The GPU pool,
model sizes, bandwidths, and calibration points carry a `ProvenanceValue` with a typed
classification (`analytical`, `theoretical_floor`, or `empirical_range`) and a non-empty
source description. These coefficients are explicit/configurable; empirical-range values
are illustrative calibrations, not measurements from the benchmark host.

Recovery compares estimated recompute and round-trip offload costs:

```text
recompute_ms = (prompt_tokens + generated_tokens) / prefill_tokens_per_second * 1000
offload_ms   = 2 * current_kv_bytes / effective_pcie_bytes_per_ms
```

It picks the lower-cost action, preserves already-generated tokens, and releases the
request's HBM KV pages. HBM/CPU/cold transfer paths are modeled separately.

### UARS, drift, and metrics

UARS computes a dimensionless priority from normalized inputs. With wait `w`, TTFT SLO
`s`, reserved memory `m`, unified pool `M`, uncertainty `q`, residency affinity `a`, aging
coefficient `alpha`, and weights `(w1, w2, w3, w4)`, the implementation uses:

```text
urgency = w/s
if w > s: urgency += alpha * ((w - s)/s)^1.5
score = w1*urgency + w2*a - w3*min(m/M, 1) - w4*clamp(q, 0, 1)
```

Defaults are `(1.5, 2.0, 1.0, 1.2)` and `alpha=2.0`; locked score vectors evaluate to
`2.078`, `-0.619`, `2.542`, and `8.493`. During drift cooldown, urgency weight rises by
30% and residency weight is halved; declining tenants are passed to shift-aware eviction.
The detector uses a bounded rolling window and:

```text
TVD(p,q) = 0.5 * sum_i |p_i - q_i|
JSD(p,q) = 0.5 * KL_2(p || m) + 0.5 * KL_2(q || m),  m = (p+q)/2
```

The locked numerical tests include stable-mix `TVD=0.02`, `JSD=0.0003997779433`, and
shifted-mix `TVD=0.55`, `JSD=0.2558200681`. Fairness is Jain's index over each adapter's
inverse average slowdown, `J=(sum x)^2/(n*sum x^2)`; locked anchors are `0.7153082` and
`0.9913416`.

Runs report p50/p95/p99 TTFT, inter-token latency (ITL), end-to-end latency, request and
token throughput, TTFT/TBT SLO attainment, inverse-slowdown Jain fairness, adapter-cache
hit rate, peak HBM use, PCIe swap bytes, prefix-cache hits, drift events, and recovery
counts.

## Discrete-Event Simulator Results

Command:

```bash
multilora-sim benchmark --config configs/benchmark_matrix.yaml
```

Recorded on 2026-12-12 with the default seed and configuration:

- **25,000 policy-request executions** in 25 policy/scenario runs (5,000 generated
  scenario requests replayed under five policies; not 25,000 unique request arrivals).
- **216.35 s** measured for trace generation plus simulation (export/chart writing is
  outside the benchmark's internal timer).
- **9.36 MiB** Python `tracemalloc` peak for trace generation and simulation.
- **166.26 MiB** maximum process RSS for the CLI process, measured on Linux with
  `resource.getrusage(RUSAGE_CHILDREN)` around that same benchmark invocation.

| Policy | Scenario | P95 TTFT (ms) | Requests/s | Jain |
|:--|:--|--:|--:|--:|
| FCFS | steady_uniform | 28274.777 | 30.51 | 0.9976 |
| Adapter-First | steady_uniform | 26392.796 | 34.72 | 0.9407 |
| VTC | steady_uniform | 20152.971 | 41.01 | 0.9830 |
| MeSSApproxScheduler | steady_uniform | 25995.096 | 34.76 | 0.9398 |
| UARS | steady_uniform | 28107.695 | 30.69 | 0.9976 |
| FCFS | skewed_zipf | 23708.962 | 35.78 | 0.9642 |
| Adapter-First | skewed_zipf | 22580.045 | 38.84 | 0.8607 |
| VTC | skewed_zipf | 18713.226 | 44.86 | 0.6796 |
| MeSSApproxScheduler | skewed_zipf | 22507.033 | 39.20 | 0.8821 |
| UARS | skewed_zipf | 23641.197 | 35.86 | 0.9652 |
| FCFS | abrupt_shift | 19328.124 | 43.18 | 0.9311 |
| Adapter-First | abrupt_shift | 19328.124 | 43.18 | 0.9311 |
| VTC | abrupt_shift | 17707.123 | 47.08 | 0.7399 |
| MeSSApproxScheduler | abrupt_shift | 20006.041 | 43.18 | 0.9990 |
| UARS | abrupt_shift | 19352.113 | 43.13 | 0.9308 |
| FCFS | high_uncertainty_longtail | 54570.121 | 15.33 | 0.9976 |
| Adapter-First | high_uncertainty_longtail | 54826.145 | 16.13 | 0.9713 |
| VTC | high_uncertainty_longtail | 49684.937 | 16.68 | 0.9782 |
| MeSSApproxScheduler | high_uncertainty_longtail | 54120.384 | 15.79 | 0.9687 |
| UARS | high_uncertainty_longtail | 54417.191 | 15.34 | 0.9977 |
| FCFS | tight_vram_adversarial | 106476.085 | 8.59 | 0.9017 |
| Adapter-First | tight_vram_adversarial | 91550.214 | 10.00 | 0.5506 |
| VTC | tight_vram_adversarial | 93704.884 | 9.91 | 0.9446 |
| MeSSApproxScheduler | tight_vram_adversarial | 95009.929 | 9.58 | 0.6065 |
| UARS | tight_vram_adversarial | 105820.527 | 8.59 | 0.8203 |

In this single-seed run, VTC had the lowest P95 TTFT in four scenarios; Adapter-First
was lowest in the tight-VRAM case. This came with fairness trade-offs (notably VTC's
Jain values of 0.6796 on Zipf traffic and 0.7399 after abrupt shift). UARS did not
universally dominate the baselines. The default TTFT SLO is 500 ms, far below many
simulated P95 values here, so SLO attainment is low; treat these values as a comparison
of this configured model, not as a production capacity estimate. The run is deterministic
but uses one seed and one synthetic trace per scenario—there are no confidence intervals.

The RSS figure is the CLI process's OS-reported peak resident set during this one
sandbox run; it is not a 4 GB laptop measurement. `tracemalloc` tracks Python allocations
and does not account for every native allocation, while RSS includes the process's
resident Python/NumPy/native memory. It is intentionally reported alongside, not in
place of, the external RSS measurement.

### UARS ablation and unseen-seed check

The recorded command used 200 requests per scenario, seed 42 for the training split, and
seed 10049 for the unseen split. The three-candidate weight search uses the training
seed's high-uncertainty workload. There are 60 scored rows (two splits × five scenarios
× six variants). Values below are unweighted means across the five scenario-level rows;
P95 is the mean of five per-scenario P95s, not a pooled-request percentile.

| Variant | Train mean P95 TTFT (ms) | Train Jain | Unseen mean P95 TTFT (ms) | Unseen Jain |
|:--|--:|--:|--:|--:|
| full_uars | 9515.615 | 0.9052 | 9703.756 | 0.9090 |
| no_uncertainty | 9485.213 | 0.9058 | 9726.410 | 0.9089 |
| no_drift | 9515.704 | 0.9052 | 9698.454 | 0.9068 |
| no_aging | 9445.804 | 0.8790 | 9648.999 | 0.8889 |
| reservation_static | 9632.367 | 0.9075 | 9653.138 | 0.9125 |
| reservation_calibrated | 9515.615 | 0.9052 | 9703.756 | 0.9090 |

These small synthetic runs do not establish a universally best configuration: for
example, disabling aging slightly lowered the mean per-scenario P95 here while lowering
mean fairness. Inspect the per-scenario rows in `artifacts/ablation_results/ablation.md`
when reproducing the run.

## Real-GPU Pilot Validation (Tesla T4)

![Real GPU Latency-Fairness Trade-Off](docs/results/real_gpu_t4_pilot/real_gpu_latency_vs_fairness_linkedin.png)

**This is a separate evaluation from the discrete-event simulator results above.** The
simulator section reports 25,000 policy-request executions using an analytical,
pinned-RAM swap model; the results below were measured on a Google Colab Tesla T4 with
`Qwen/Qwen2.5-1.5B-Instruct` in FP16 and eight rank-16 PEFT adapters. At most three
adapters were GPU-resident. Peak VRAM was 3.23 GiB, and mean PEFT swap stall was 758.3 ms.

The pilot results table below is transcribed directly from
[`real_gpu_summary.csv`](docs/results/real_gpu_t4_pilot/real_gpu_summary.csv); values
retain the CSV precision.

| Scenario | Policy | P50 TTFT | P95 TTFT | Req/s | Jain Fairness | Hit Rate | Swaps | Mean Swap ms |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| skewed_zipf | FCFS | 25709.220265474985 | 49435.47384131543 | 0.5494501607799716 | 0.9662762591230593 | 0.25 | 18 | 774.5722884999964 |
| skewed_zipf | Adapter-First | 7254.7293306249685 | 49340.00774846886 | 0.6743083747371782 | 0.6394946688877112 | 0.7833333333333333 | 5 | 740.3234495999868 |
| skewed_zipf | VTC | 23328.59811989067 | 56110.89051665412 | 0.5833736281481761 | 0.751410622386472 | 0.38333333333333336 | 14 | 777.2252234999704 |
| skewed_zipf | UARS | 15279.376802903698 | 33181.50820820696 | 0.6524706401519069 | 0.982831800715009 | 0.31666666666666665 | 16 | 750.2054059999991 |
| abrupt_shift | FCFS | 24549.83631562334 | 42870.64568761397 | 0.5912785592758218 | 0.867953834447058 | 0.21666666666666667 | 18 | 803.2911192222324 |
| abrupt_shift | Adapter-First | 9217.60832713352 | 44455.69014587252 | 0.6386265916412073 | 0.7006560180340596 | 0.6333333333333333 | 8 | 700.4747231249837 |
| abrupt_shift | VTC | 25554.761660267046 | 69984.45560965403 | 0.5532997502503396 | 0.6744339355595164 | 0.2 | 20 | 763.851222799974 |
| abrupt_shift | UARS | 18639.828712986742 | 38428.187778281936 | 0.6031880277953278 | 0.7757147278658223 | 0.35 | 16 | 756.7976166250077 |

### Pilot outcomes and limitations

- On Zipf-skewed traffic, UARS achieved the lowest P95 TTFT (33,182 ms) and highest
  Jain fairness (0.983).
- After the abrupt popularity shift, UARS had the lowest P95 TTFT (38,428 ms), while
  FCFS had higher Jain fairness (0.868 versus 0.776 for UARS).
- This is a single-seed pilot (`seed=42`) with 60 requests per scenario. PEFT loading
  from disk/CPU (about 758 ms per swap) is slower than pinned-RAM DMA in production
  S-LoRA/vLLM deployments (about 10–40 ms), magnifying swap penalties on VTC. Treat
  this as a real-GPU pilot, not a production-scale comparison.

### Reproduce the pilot

1. Open the [Tesla T4 Colab notebook](experiments/colab/ShiftGuard_Real_GPU_Colab_T4.ipynb).
2. In Colab, select a Tesla T4 GPU runtime and connect.
3. Run all notebook cells to reproduce the pilot and export its results.

## Quality checks

```bash
ruff check src tests
ruff format --check src tests
mypy --strict src
pytest --cov=multilora_sim --cov-report=term-missing --cov-fail-under=90
```

The CI workflow runs the same lint, format, strict typing, and 90%-coverage gates. The
verified local result for this snapshot (2026-12-12) was **70 tests passed, 95.15%
coverage**, with Ruff and strict mypy clean. The reference environment was Python 3.11.2
on Linux; no GPU was used. For a lightweight local configuration check, use
`python scripts/init_env.py --check`.

## Layout

```text
src/multilora_sim/
  core/          schemas, enums, hardware arithmetic, hot-loop dataclasses
  sources/       deterministic synthetic traces and bounded CSV/JSONL loader
  predictor/     five-quantile MLLP-inspired output-length predictor
  memory/        shared HBM pages, adapter tiers, prefix-cache isolation
  engine/        event simulation, latency and online recovery models
  drift/         rolling TVD/JSD detector
  schedulers/    FCFS, Adapter-First, VTC, MeSS approximation, UARS
  evaluation/    metrics, policy/scenario benchmark, ablation/generalization
  storage/       CSV/JSONL/JSON/Markdown and optional PNG exports
```

## Limitations

- This is an analytical simulator; it does not model real kernels, actual model weights,
  GPU contention, CUDA streams, or production serving-system overheads.
- Several throughput/transfer coefficients are explicitly marked `empirical_range` and
  are configurable. The supplied profiles are calibration inputs, not measurements from
  the GPU named in a preset.
- The default benchmark uses one seed and paired synthetic traces. Performance differences
  are descriptive, not statistically significant conclusions.
- MeSS is deliberately labeled an approximation. Its output must not be presented as an
  exact M-LoRA result.
