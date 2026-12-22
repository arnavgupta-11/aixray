# Design decisions

Each decision that would be hard to reverse has a short record in
[docs/design-decisions/](docs/design-decisions/): the context, the choice, the
alternatives considered and the consequences. Add a new numbered file for a
new decision; to change one, add a record that supersedes it rather than
rewriting history.

| # | Decision | Why it matters |
|---|---|---|
| [0001](docs/design-decisions/0001-in-house-json-reader.md) | In-house JSON reader for manifests | Exact line/column positions for every diagnostic, 64-bit integers, a depth limit, and no third-party runtime dependency |
| [0002](docs/design-decisions/0002-schema-1.0-scope.md) | Restrictions in manifest schema 1.0 | What manifests can express in v0.1 (rank ≤ 8, no scalars, no batched matmul) and why |
| [0003](docs/design-decisions/0003-reference-semantics.md) | Reference numerics, broadcasting and input generation | Double accumulation, broadcasting rules, and bit-identical inputs on every platform |
| [0004](docs/design-decisions/0004-regression-statistics.md) | Regression verdicts need independent runs | At least 3 runs per side before a definitive verdict, so noise is not reported as a regression |
| [0005](docs/design-decisions/0005-local-web-app.md) | The user interface is a local web app over the CLI | One source of truth (the CLI), no extra dependencies, localhost-only with a token |

Smaller choices made in v0.1.1, recorded here because they have no ADR:

- **One check command.** `scripts/check.sh` is what CI runs, so "passes
  locally" and "passes in CI" mean the same thing.
- **Pinned supply chain.** GitHub Actions and GoogleTest are pinned to commit
  hashes and the Python tools to exact versions; updating them is a
  deliberate change.
- **Type-check with Python 3.12 rules, support 3.10.** mypy needs 3.12 to read
  NumPy's type stubs; ruff enforces 3.10 syntax so the package still runs there.
