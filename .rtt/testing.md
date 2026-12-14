# Testing Requirements

## Test selection

- Pure `linalg` changes: targeted unit tests plus nearby attention tests.
- Attention strategy changes: targeted unit tests and `tests/integration/test_attention_pipeline.py` when applicable.
- Model integration changes: integration tests and a representative example.
- Kernel or binding changes: CPU tests where possible plus CUDA-marked tests on a CUDA host.
- Public API changes: import and compatibility coverage.

## Requirements

- Test observable behavior rather than implementation details.
- Use dtype-appropriate tolerances for tensor comparisons.
- Cover shape, dtype, device, masks, fallback, and invalid-input behavior when relevant.
- Mark `slow`, `gpu`, `cuda`, and `benchmark` tests using configured markers.
- Never weaken a test to hide a regression.

## Commands

From the repository root:

```sh
uv run pytest tests/unit/test_<area>.py
uv run pytest tests/integration/test_attention_pipeline.py
uv run pytest
```

For CUDA work, run the relevant tests on a CUDA-capable environment and report hardware/toolchain limits when unavailable.
