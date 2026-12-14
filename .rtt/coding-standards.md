# Coding Standards

## General

- Prefer modifying existing interfaces over duplicating behavior.
- Keep changes narrowly scoped to the current requirement.
- Preserve public tensor shapes, dtypes, devices, and documented semantics.
- Add or retain CPU behavior for modules that can be tested without CUDA.
- Make GPU capability checks explicit; do not assume CUDA is available.
- Do not introduce generated artifacts, benchmark results, or secrets into source control.

## Python

- Support Python 3.9+.
- Add type annotations to new functions and methods.
- Use the project Black width of 88 and Ruff rules from `pyproject.toml`.
- Keep import order compatible with isort's Black profile.
- Use descriptive names and small, testable functions.
- Avoid broad exception handling; preserve the original error context.

## PyTorch and numerical code

- Preserve device and dtype intentionally.
- Validate shape assumptions at module boundaries.
- Test both correctness and numerically stable fallback behavior.
- Use tolerances appropriate to the dtype; avoid exact floating-point equality except for discrete outputs.
- Mark CUDA-dependent tests and keep them skippable on CPU-only runners.

## CUDA/C++

- Keep host bindings separate from kernel implementation.
- Reuse existing launch helpers and checks in `src/adaattn/kernels`.
- Add a fallback or clear error for unsupported toolchains and architectures.

## Quality commands

```sh
uv run pytest
uv run ruff check .
uv run black --check .
uv run mypy src/adaattn
```

Run only commands relevant to changed files when full-suite execution is impractical, then state the limitation.
