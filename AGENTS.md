# Agent notes

## Shared library contract

- This workspace is consumed by `kindlingai/cli` and `kindlingai/kindling-operator` via git tags (`vX.Y.Z`). Keep public items backward-compatible within a minor release or coordinate bumps across both consumers.
- Workloads, routes, generation routes, backends, and `[serve]`/`[weights.extra]` keys come from `tesserax --cli-json` via `crates/kindling-core/src/surface.rs`. Do not hand-list workload names (`scripts/check-workload-literals.sh` enforces this).
- Tests read `target/tessera-cli.json`; run `scripts/tessera-cli-json.sh` once before `cargo test --workspace`.

## Checks

- Run `tools/stickler.sh lint --base origin/main` before pushing.
- PRs touching CI, lint rules, release keys, the toolchain or docs get `needs-human-review`. A maintainer removes it after review.
