# Engineering guide

- Keep Pydantic v2 at configuration/trace/report boundaries; hot-loop state uses slotted dataclasses.
- Keep runtime dependencies lightweight. Never add torch, transformers, peft, vllm, or CUDA to core dependencies.
- Use seeded `numpy.random.Generator` instances; never use global randomness.
- Memory accounting is in binary MiB. Preserve `used_kv_pages + used_adapter_pages + free_pages == total_pages`.
- Prefix-cache keys must include adapter ID, base-model revision, and prefix hash.
- `MeSSApproxScheduler` is a documented greedy Unified-Paging approximation, not an exact reproduction.
- Hardware and latency parameters require provenance and a source.

## Verification

Run `ruff check src tests`, `ruff format --check src tests`, `mypy --strict src`, and `pytest --cov=multilora_sim` before committing. Do not weaken locked numerical assertions to match an implementation.
