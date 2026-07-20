# Contributing to pairsmodel

Thanks for your interest in contributing. This project is a research/education
pairs-trading engine — keep changes focused, tested, and clearly documented.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

`pyproject.toml` is the source of truth for dependencies. `requirements.txt` is
a convenience mirror of the runtime stack and is optional if you install with
`pip install -e ".[dev]"`.

## Running tests

```bash
pytest
```

Prefer synthetic fixtures over live market downloads in unit tests so CI stays
fast and deterministic.

## Pull requests

1. Open an issue first for larger changes when practical.
2. Keep PRs focused on one concern.
3. Add or update tests for behavior changes.
4. Update `CHANGELOG.md` under `[Unreleased]` when the change is user-visible.
5. Fill out the pull request template.

## Code style

Match the surrounding code: type hints where the module already uses them,
docstrings for public helpers, and clear CLI help text for user-facing flags.

## Code of conduct

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
