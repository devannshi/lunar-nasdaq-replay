# The moon, the Nasdaq and 5,764,801 trading rules

[**Read the four-page paper (PDF)**](Lunar-Nasdaq-Replay.pdf) · [Reproduce the results](#reproduce) · [See phase returns](results/phases.csv)

An independent replay of [Yousif's Nasdaq moon-phase experiment](https://www.tiktok.com/@hedgeorsink/video/7725182110092283149). The most important choice in this backtest is **what to optimize again in the placebo**.

On 742 training sessions our fitted map made 10,549 NQ points. Hold those winning actions fixed, move the calendar, and just **3 of 742** alignments do as well. Let every shifted calendar choose its own actions, as the real one did, and **346 of 742** do. These are reference frequencies, not proof of causation or independent trials.

![Training scores after repeating the search](results/selection.png)

## Replay of the published rule

| Window | Sessions | Gross NQ points | Profit factor | Max drawdown, points |
|---|---:|---:|---:|---:|
| Earlier check, 2017–20 | 990 | −2,328.25 | 0.904 | 3,865.25 |
| Training dates, 2021–23 | 742 | +10,118.75 | 1.293 | 2,473.75 |
| 2024–25 | 494 | −2,469.50 | 0.922 | 3,704.25 |
| 2026 through October 20 | 195 | +6,768.75 | 1.503 | 1,478.75 |
| **All dates after training** | **689** | **+4,299.25** | **1.095** | **4,849.50** |

The post-training period gained 6.24 points per session. Its 21-session block bootstrap interval spans −9.53 to +23.03. The isolated 2026 result is stronger, but the video already singled out that year. These are retrospective checks, not a prospective test.

![Post-training P&L by rule](results/replay.png)

## Where did the 2026 gain come from?

The 23 full-moon sessions contributed **46.78% of simulated gross profit but none of the advantage over the benchmark**. Both strategies were long all day then. Short positions helped on 76 days that fell in aggregate. The last-hour trades lost money, but lost less than the full-day benchmark.

| Decision, Jan 2026 through Oct 20 | Sessions | Video rule | Day long | Difference (points) |
|---|---:|---:|---:|---:|
| Full moon, long | 23 | +3,166.25 | +3,166.25 | 0.00 |
| Other long days | 50 | +1,863.75 | +1,863.75 | 0.00 |
| Short days | 76 | +2,055.25 | −2,055.25 | +4,110.50 |
| Last hour only | 46 | −316.50 | −1,476.50 | +1,160.00 |
| **Total** | **195** | **+6,768.75** | **+1,498.25** | **+5,270.50** |

Run `python attribution_check.py` to reconcile these numbers from the aggregate tables without downloading market data. The same short-day and last-hour decisions trailed the benchmark by 857 points in 2024–25.

## Reproduce

Python 3.12; no trading account or keys. The repository contains aggregate results, **not** the underlying tapes. Check the data providers' terms before downloading for your own research.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py --check
python -m unittest -v
python study.py --check data/comparison.zip
```

For the primary analysis only, run `python fetch.py` and `python study.py` without arguments. The tests compare freshly calculated tables to the checked-in tables; without data the integration test skips. Use --out another_folder to preserve existing outputs. If the optional Kaggle download requires a sign-in, save its version 1 ZIP to data/comparison.zip yourself. Changed hashes intentionally stop the analysis.

## How to read the experiment

1. **Market.** [Syncster NQ](https://huggingface.co/datasets/Drece/historical-market-data/tree/e014af6788ee1a53bfd2267e963b3fb2597af70a/data/futures/1m), continuous one-minute futures, UTC converted to New York. Use [XNYS](https://github.com/gerrymanoim/exchange_calendars) as a US cash-hours calendar, not the CME overnight schedule. Of 2,443 full sessions starting January 2017, 22 lack one or more marks. Exclude those and 20 short days; do not fill. The 09:30 volume jump supports left-labeled bars. Compare overlapping intraday changes with [TGT Analytics](https://www.kaggle.com/datasets/tgtanalytics/nq-futures-1min-bar-2022-2025) right-labeled bars (regular VWAP starts 09:31). Correlations exceed 0.9998 for all three windows over 729 common dates. This checks alignment, not exchange provenance, individual contract rolls or execution.
2. **Signal.** At 09:30 ET compute geocentric lunar minus solar ecliptic longitude of date using [PyEphem](https://rhodesmill.org/pyephem/quick.html). Round to the nearest 45° sector; new moon is [337.5°,360°) or [0°,22.5°). This clock is calculable ahead of the open. No price feature selects a day's phase.
3. **Windows.** Day = 09:30 open to 15:59 bar close, first = 09:30 open to 10:29 close, last = 15:00 open to 15:59 close. Long earns exit minus entry, short its negative, flat zero. One contract, no overnight holdings, compounding, stop or intrabar mark. NQ point value is [$20](https://www.cmegroup.com/markets/equities/nasdaq/e-mini-nasdaq-100/specs). No claim that historical marks were executable.
4. **Map.** In order from new moon through waning crescent the video grid reads last long, day short, last short, day short, day long, day short, day long, day long. A separate “1H” label motivates the both-first sensitivity. Exact cutoffs, rolls, costs and exclusions are unknown. The clip reports 610 training trades and a 225-trade 2026 MNQ-based replay; our NQ sample and counts differ. The clip's 10,000 shifted-calendar procedure is not fully specified.
5. **Fit.** Add gross points in each of 8 × 7 cells. Maximizing each row separately exactly maximizes total points across 7⁸ action maps because days share no constraints. Flat wins ties, then the first listed action. Never optimize the published map. Fit the separate local map on 2021–23 only and freeze. This is not a search over 5.76 million independent strategies.
6. **Inference.** Rotate the entire phase sequence by every possible trading-session lag including zero. For the training comparison hold the locally trained actions fixed, then repeat the search at each rotation. As a separate stress test permute all training labels 10,000 times preserving counts but destroying runs (seed 2027); 6,142 optimized draws match or exceed actual. For fixed maps also shuffle actions within year × month × weekday (4,999 draws, seed 19, plus actual). Neither stationarity nor exchangeability is guaranteed. The clocks, dates, boundaries and diagnostics are correlated exploratory comparisons, not multiple independent discoveries.
7. **Risk.** Profit factor = gains divided by absolute losses; max drawdown is measured at daily exits including starting zero. Annualized mean/SD uses √252 on point P&L, not a return on capital. Costs in returns.csv are round-trip points per trade, deducted after choosing the rule. No margin model. Bootstrap intervals use 10,000 circular block resamples of the fixed daily series or paired differences, seed 2027, percentile endpoints; no adjustment for selection.

## Output guide

[Returns and costs](results/returns.csv) · [phase by action totals](results/phases.csv) · [reference tails](results/references.csv) · [block intervals](results/uncertainty.csv) · [data audit](results/audit.json)

[Boundary](results/boundary.csv) adds degrees to the signal. [Placebo clocks](results/placebos.csv) run at constant periods in calendar days aligned on the first training morning. [Concentration](results/concentration.csv) drops the five largest gains or symmetrically trims five from each tail, for diagnosis only. Post includes 2024 through the last available session. No execution, order routing or live trading.
