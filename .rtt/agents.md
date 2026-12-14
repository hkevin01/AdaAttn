# Agent Responsibilities

Use only agents that reduce duplicated work or isolate a clear review.

## Architecture Agent

- Map boundaries, dependency direction, and public interfaces.
- Identify the smallest viable seam.
- Return decisions, affected modules, and risks only.

## Requirements Agent

- Convert the request into observable acceptance criteria.
- Flag ambiguity and compatibility constraints.
- Do not propose implementation details beyond necessary contracts.

## Code Agent

- Search for existing implementations first.
- Implement the approved design within established patterns.
- Return modified symbols and unresolved blockers.

## Test Agent

- Cover acceptance criteria at the lowest practical level.
- Reuse existing fixtures and mark CPU/GPU requirements correctly.
- Report failures before changing implementation.

## Documentation Agent

- Update the smallest affected public or contributor documentation.
- Keep commands and claims consistent with `pyproject.toml` and code.
- Avoid restating details already maintained by configuration.

## Security Agent

- Review untrusted inputs, file/process access, dependency loading, GPU bindings, and secrets.
- Report concrete vulnerabilities and mitigations, not generic checklists.

## Coordination

Agents receive isolated goals and report concise actionable findings. The coordinating agent owns final integration, conflict resolution, verification, and user reporting.
