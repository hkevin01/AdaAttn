# Project Memory

Last updated: 2026-12-14

## Project summary

AdaAttn is a GPU-aware PyTorch attention research project that adapts numerical precision and matrix rank. The package uses a `src` layout and exposes attention APIs lazily from `adaattn.__init__`.

## Architecture summary

- Core attention strategies: `src/adaattn/attention/`.
- Numerical helpers: `src/adaattn/linalg/`.
- CUDA/Triton and bindings: `src/adaattn/kernels/`.
- Integrations: `src/adaattn/models/`.
- Support utilities: `src/adaattn/utils/`.

## Dependency map

- `models` composes attention behavior.
- `attention` depends on shared numerical and kernel facilities.
- `linalg` should remain independent of higher-level modules.
- Tests, examples, benchmarks, and scripts consume the package rather than being runtime dependencies.

## Current task state

- RTT source-of-truth documentation initialized.
- No product code changes requested yet.

## Discovered issues

- `README.md` badge describes BSD-3-Clause while `pyproject.toml` declares MIT; resolve before publishing.
- `pyproject.toml` references `scripts.profile:main`, but no `scripts/profile.py` is present in the provided workspace.
- Public performance and quality claims should be validated against reproducible benchmark results before being treated as guarantees.

## Completed work

- Added concise RTT guidance for architecture, standards, workflow, agents, documentation, testing, and memory.
