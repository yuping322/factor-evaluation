# AGENTS.md — factor-evaluation (v2.0.0 Frozen Referee API)

## Maintenance / Bug-Only Freeze

`factor-evaluation` is **feature-frozen (Bug-only maintenance mode)** as the cross-sectional factor evaluation and 6/7-Gate admission referee.

## Hard Boundaries

- **Referee only**: owns sample counting, unified quantile grouping, cross-sectional statistical inference, equal-weight canonical factor portfolios, and `factor_manifest/1.0`–`1.1` validation.
- **Zero strategies / zero portfolio optimization / zero reverse imports**: only depends on `quant-core` (`>=1.0.2,<1.1`). Never import `qsearch`, `factor_compute`, `alpha_governor`, `strategy_builder`, `strategy_evaluation`, `factor_portfolio_engine`, `short_alpha_admission`, or `analysis_v2`.
- **Allowed changes**: bug fixes, numerical/statistical soundness hardening, and contract compatibility fixes only. Follow `docs/framework_contracts.md`.

## Required Checks Before Push

```bash
ruff check src tests docs/examples/acceptance.py
pytest -v
python docs/examples/acceptance.py --reference
python docs/examples/acceptance.py --package
```
