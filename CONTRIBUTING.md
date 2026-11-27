# Contributing

Use the locked Python and web dependencies in the README. Keep engine and checkpoint fixtures synthetic or separately licensed. Run portable checks from the repository root.

```sh
uv sync --locked
npm --prefix web ci
npm --prefix web run check
npm --prefix web run build
uv run ruff check src tests tools examples
uv run ruff format --check src tests tools examples
uv run mypy --check-untyped-defs --ignore-missing-imports src/metallab
uv run pytest -q
uv build --no-build-isolation
uv run python tools/check_distribution.py dist/*.whl dist/*.tar.gz
(cd web && npx playwright install chromium && PATH="../.venv/bin:$PATH" npm test)
```

Onboarding a new adapter starts with a pinned immutable checkout and a known input. Implement runtime identity, safe local model preflight and a bounded trusted command in `src/metallab/adapters`. Preserve raw output and return normalized metrics, units, lifecycle boundaries, token evidence and explicit limitations. Supply malformed and unsupported examples along with parser fixtures. Tie any approved setting to a finite schema. Document setup and a physical baseline before advertising support.

For a regression, include a redacted report, pinned baseline and candidate identities, workload hashes, paired raw references, guardrails and reproduction steps. Explain observed behavior on the tested machine. Use a small synthetic reproduction when source or weights are private. Run native acceptance manually on a trusted Mac. Public pull request jobs run portable fixtures.

Write each commit in English. Describe the motivation, affected behavior, verification commands and scope of any measured result.
