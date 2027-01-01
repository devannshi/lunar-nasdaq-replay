# Seven walk-forward tests of a lunar trading rule

This extension uses the same continuous NQ minute-bar source and session/angle construction as the original study. Source URL and SHA-256 are in inputs.py. Raw data is never bundled. Run these commands from the repository root after activating a Python 3.12 environment. This extension imports the original project’s inputs.py and research.py.

```sh
python -m pip install -r requirements.txt
python fetch.py
cd walkforward
PYTHONPATH=.. python walkforward.py --data ../data/NQ.parquet
PYTHONPATH=.. NQ_PATH=../data/NQ.parquet python -m unittest -v
```

Results: [year by year](results/fold_results.csv) · [rules fitted in each year](results/map.csv) · [paired intervals](results/bootstrap.csv) · [calendar comparisons](results/null_summary.csv).
The strategy made 3,820 points before costs over 1,675 sessions. Buying each equity-session open and selling the close made 4,794.50. The 2026 sample stops October 20.

## Design

For each evaluation year 2020–2026 (last date October 20, 2026), choose the profit-maximizing action for each phase using only the three preceding calendar years; freeze and score in the evaluation year. No overlapping test sets. The first training window begins January 2017. A one-action policy (optimized among all seven actions on same training dates) and a constant day-long policy are separate comparators. No refitting to costs. The published video rule is shown only as a retrospective comparison; this is not prospectively locked research.

Primary objective is gross additive NQ points per contract. To assess price-level sensitivity, compare point-fitted policy by entry-normalized P&L, and refit the entire procedure using entry-normalized P&L as the objective. Entry bps = 10,000 times signed price change divided by entry price (09:30 open or 15:00 open as applicable). These basis points are additive exposure-normalized P&L, not compound returns or portfolio returns. Continuous contract adjustment may shift denominators; normalization is a robustness exercise, not a substitute for contract-level execution data. Cost scenarios subtract 0, 1, 2 points per completed trade ($0, $20, $40 per NQ contract), including separately normalized costs for each strategy's own entry. Gross, net, daily-close drawdown, win rates, position-day counts, annualized mean / standard deviation, and paired active information ratio are in fold_results.csv. Annualization uses sqrt(252) and does not imply a capital-return Sharpe. NaN indicates an undefined denominator. The rolling single comparator is refitted every year.

The paired circular moving-block interval combines out-of-sample daily differences for each complete evaluated path, including annual boundaries; 10,000 draws at each 5/21/42/63-session block length, fixed seed 2027. The interval summarizes uncertainty conditional on this chosen method, does not refit bootstrap histories, and does not correct for prior specification selection. Date-based pseudo-OOS is not independent of researchers having observed the episode retrospectively.

Three comparison families each rerun all seven training folds and score corresponding holdouts:
- All 2,421 cyclic shifts over retained sessions, preserving phase counts/runs globally apart from wrap seam (includes observed alignment).
- 360 one-degree shifts in geocentric elongation; phase-label rotations can repeat identical optimized policies.
- 736 constant-period clocks: 24–35 days in 0.5-day increments, 32 initial offsets 11.25 degrees apart. Elapsed time is UTC elapsed calendar time from first sample open.
These are retrospective calendar placebos. Future ephemeris timestamps are deterministic and not future market observations. Frequency comparisons are descriptive, not independent p-values; period, phase, offset, time-of-day and calendar choices are correlated. No claim of a causal lunar effect. Each null row is aggregate only.

The source-backed regression uses a separate groupby-based training implementation, and a future-return perturbation test confirms each year's fitted decisions do not depend on its test outcomes. The three tests passed using the actual source. All inference remains conditional on the source data and assumptions; expiry rolls, effective execution and missing source bars are not independently verified.
