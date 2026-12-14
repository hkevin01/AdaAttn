# Workflow

## Before changes

1. Read `.rtt/README.md` and only the relevant RTT documents.
2. Read `.rtt/memory.md` before rescanning code.
3. Identify the smallest affected component and existing implementation.
4. Inspect dependencies, adjacent tests, and relevant configuration.
5. Record assumptions or unresolved conflicts.
6. For nontrivial behavior, add or identify a failing test first.

## During implementation

- Reuse existing helpers and modules.
- Prefer modifications over rewrites.
- Keep one coherent concern per change.
- Update task state in `.rtt/memory.md` without recording transient noise.
- Stop for user input when a required behavior or compatibility choice is ambiguous.

## Before completion

1. Run targeted tests for modified behavior.
2. Run relevant lint, format, or type checks.
3. Update affected documentation and examples.
4. Report modified files, tests run, failures, and remaining risks.
5. Do not claim success without command output.

## Scope scaling

- Small: inspect relevant files directly; one specialist is sufficient.
- Medium: coordinate requirements, code, and test reviews.
- Large: map architecture and dependencies first, then create and follow an implementation plan.
