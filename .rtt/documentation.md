# Documentation Requirements

## Update when

- Public APIs, supported shapes, dtypes, devices, or fallback behavior change.
- Installation, commands, dependencies, or project layout change.
- Research assumptions or benchmark methodology change.
- A workaround or non-obvious architectural decision would otherwise be rediscovered.

## Locations

- `README.md`: project overview and primary usage.
- `docs/`: design, progress, plans, and research methodology.
- `examples/`: executable examples kept aligned with public APIs.
- `.rtt/`: agent workflow and source-of-truth project guidance.

## Standards

- Document measured claims as measured; do not present targets as achieved results.
- Keep examples executable and minimal.
- Prefer source links to duplicated configuration details.
- Do not update research result claims without rerunning the relevant benchmark.
- Keep `.rtt` files concise and progressively disclose detail into existing project docs where possible.
