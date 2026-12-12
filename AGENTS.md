# Agent rules

1. Read `features.json` and `progress.txt` before each phase; update them only after verification passes.
2. Use red-green TDD for math, cache isolation, paging, scheduling, and recovery changes.
3. Keep modules focused, typed, deterministic, and free of circular imports.
4. Never silently swallow exceptions or mark an unverified feature passing.
5. Do not commit generated benchmark data or large artifacts unless explicitly required.
6. No GPU stack in core dependencies; no Pydantic models in hot loops.

## Code Review Rules

- Check exact MiB, UARS, TVD/JSD, and Jain-index anchors.
- Check page conservation and tenant-isolated `(adapter_id, base_revision, prefix_hash)` keys.
- Check cold loads do not stall active decode, and recovery preserves generated tokens.
- Check every hardware constant has provenance/source and MeSS approximation disclosures remain explicit.
- Check the full test/type/lint/format gates and inspect `git diff` before any commit.
