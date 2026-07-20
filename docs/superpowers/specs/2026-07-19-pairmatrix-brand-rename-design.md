# PairMatrix brand rename (display name only)

**Date:** 2026-07-19  
**Status:** Approved design (pending user review of this spec)  
**Scope:** Option A — brand + docs only

## Goal

Surface the product name **PairMatrix** everywhere humans read it (docs, CLI help, report titles, menus). Keep the installable Python package identity as `pairsmodel`.

## Non-goals

- Renaming the `pairsmodel/` package directory or import path
- Changing console script / `python -m pairsmodel`
- Renaming the GitHub repository or updating remote URLs
- Renaming strategy language (“pairs trading”)
- Renaming output artifact stems (`pairs_trading_*.png|md|html`)
- Renaming types such as `PairsTradingEngine`
- Regenerating checked-in sample report/chart artifacts (optional follow-up)

## Changes

### Documentation & GitHub templates

| File | Update |
|------|--------|
| `README.md` | H1 → `# PairMatrix`; keep install/run commands as `pairsmodel` |
| `CONTRIBUTING.md` | “Contributing to PairMatrix”; describe as pairs-trading engine under that brand |
| `.github/ISSUE_TEMPLATE/feature_request.yml` | Replace project-name mentions of `pairsmodel` with PairMatrix (keep CLI examples as `python -m pairsmodel`) |
| `.github/ISSUE_TEMPLATE/bug_report.yml` | No brand change required beyond any “project” prose; keep reproduction commands as `pairsmodel` |

### Packaging metadata

| File | Update |
|------|--------|
| `pyproject.toml` | `description` mentions PairMatrix; **`name` stays `pairsmodel`**; scripts/URLs unchanged |

### User-facing runtime strings

| Location | From (approx.) | To |
|----------|----------------|-----|
| `pairs.py` module docstring | Statistical Arbitrage Pairs Trading Engine | PairMatrix (pairs trading research entrypoint) |
| `pairsmodel/__init__.py` docstring | Statistical arbitrage pairs trading… | PairMatrix — statistical arbitrage pairs trading… |
| `pairsmodel/cli.py` `description` | Statistical arbitrage pairs trading… | PairMatrix: statistical arbitrage pairs trading… |
| `pairsmodel/cli.py` `prog` | `pairsmodel` | **unchanged** |
| `pairsmodel/pathway.py` menu banner | `Pairs trading pathway` | `PairMatrix pathway` |
| `pairsmodel/report/reporter.py` summary title | `PAIRS TRADING ENGINE — PERFORMANCE SUMMARY` | `PAIRMATRIX — PERFORMANCE SUMMARY` |
| `pairsmodel/report/artifact.py` MD/HTML titles | `Pairs Trading Report — A / B` | `PairMatrix Report — A / B` |
| `pairsmodel/report/plotting.py` chart title | `Statistical Arbitrage — A / B` | `PairMatrix — A / B` |

### Explicitly unchanged

- All `from pairsmodel…` imports and tests
- GitHub URLs (`github.com/abheeshah/pairsmodel`)
- Default output paths in `config.py` / CLI defaults
- Educational copy that explains what pairs trading *is* (e.g. explanations.py glossary lead-ins)

## Verification

1. Grep for human-facing project branding: titles/headings should say PairMatrix where listed above.
2. Confirm `python -m pairsmodel --help` still uses prog `pairsmodel` and mentions PairMatrix in the description.
3. `pytest` passes (string assertions on report titles updated if any tests pin old headings).

## Risks

- Low: users searching docs for the old display name may be briefly confused; package name remains findable.
- No dependency or API break.
