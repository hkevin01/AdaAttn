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

- Three high-value improvements completed and verified:
  - repaired model integration APIs and configuration propagation;
  - removed the invalid benchmark console entry point while retaining profiling;
  - aligned MIT package, README, and license metadata.

## Discovered issues

- The full unit suite has one unrelated GPU-device comparison failure in `tests/unit/test_utils.py::TestCausalMask::test_device_placement` (`cuda:0` versus unspecific `cuda`). The targeted changes have 141 other unit passes and 14 focused/integration passes.
- Public performance and quality claims should be validated against reproducible benchmark results before being treated as guarantees.

## Completed work

- Added concise RTT guidance for architecture, standards, workflow, agents, documentation, testing, and memory.
- Added model integration regressions in `tests/unit/test_gpt_wrapper.py`.
- Added compatibility aliases for `AdaAttn` and `AdaAttnConfig`.
- Added a public `AdaAttention.reset_statistics()` method.
- Added the repository MIT `LICENSE` file.
