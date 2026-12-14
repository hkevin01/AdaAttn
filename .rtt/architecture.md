# Architecture

## Purpose

AdaAttn is a Python package for adaptive precision and rank attention, with PyTorch-facing APIs and optional CUDA/C++ acceleration.

## Layout

- `src/adaattn/attention/`: public attention modules and adaptive strategies.
- `src/adaattn/linalg/`: entropy, rank, precision, and shared linear-algebra helpers.
- `src/adaattn/models/`: model and transformer integrations.
- `src/adaattn/kernels/`: CUDA/Triton execution paths and bindings.
- `src/adaattn/utils/`: metrics, profiling, logging, and research support.
- `tests/unit/`: focused unit coverage.
- `tests/integration/`: cross-module pipeline coverage.
- `benchmarks/` and `scripts/`: measurement and research entry points.
- `examples/`: supported usage examples.

## Dependency direction

- Public attention APIs may use `linalg`, `kernels`, and `utils`.
- `linalg` must remain independent of `attention` and `models`.
- `models` may compose attention APIs but must not be imported by core attention code.
- GPU-specific code must stay behind Python-facing boundaries with a CPU or dense fallback where practical.
- Avoid adding imports from examples, benchmarks, scripts, or tests into `src/adaattn`.

## Public API

Treat exports from `src/adaattn/__init__.py` as compatibility-sensitive. Prefer extending existing modules and classes before creating parallel abstractions.

## Configuration

`pyproject.toml` is authoritative for Python versions, dependencies, formatting, typing, pytest, and coverage configuration.
