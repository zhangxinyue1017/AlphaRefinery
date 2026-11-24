# US research evaluation semantics

Phase 3B2 separates predictive evaluation from portfolio diagnostics while
retaining the historical outputs under explicit `legacy_*` names. The frozen
US panel, factor formulas, search policy, winner thresholds, and archive are
unchanged.

## Predictive metrics

Rank IC and ICIR continue to use the five-common-session close-to-close label
defined in `docs/us_temporal_integrity.md`:

```text
close[t + 5 sessions] / close[t] - 1
```

This label is for cross-sectional predictive evaluation. It is not compounded
into the corrected portfolio NAV. ICIR remains the unannualized mean daily
Rank IC divided by its sample standard deviation.

## Portfolio timing and costs

The US pilot sets `portfolio_mode: next_open_daily`:

1. The complete daily factor is observed after session `t` closes.
2. Quantile target weights are formed from that signal.
3. Entry and rebalance occur at the observed open of session `t+1`.
4. The one-session holding return is `open[t+2] / open[t+1] - 1`.
5. The next daily rebalance starts at the same `t+2` open, so the PnL periods
   are adjacent and non-overlapping.

Turnover is one half of the absolute change from the portfolio weights after
the prior holding-period price drift to the new target weights. The first
portfolio charges turnover from cash. Cost is `turnover * cost_bps / 10,000`
and is deducted once at the execution open.

An instrument without a factor or positive finite entry open is not executed
and is excluded before grouping. If an executed long or short lacks the
required exit open, the complete portfolio holding-period return, turnover,
cost, and net return are missing. The evaluator does not forward-fill a price,
fabricate a fill, or renormalize the realized portfolio around a missing exit.
Once required prices make portfolio state unknowable, later PnL also remains
missing. If grouping alone is invalid while prices remain observable, existing
positions are closed at the next open, the liquidation cost is charged, and
the portfolio stays in cash until a valid group can be formed again.

The historical implementation remains in every corrected result as
`legacy_group_backtest` and `legacy_*` summary columns. It groups the predictive
five-session labels and compounds overlapping labels daily. Its benchmark is
the same-date equal-weight mean of those labels. It is retained only for
reproducibility and is marked non-executable.

## Quantile validity and coverage

Quantile grouping uses factor values available at the signal close and entry
prices available at the next open. Ties are preserved. A date is valid only if
it has at least `max(min_stocks, n_groups)` executable observations, at least
`n_groups` distinct factor values, and `qcut` forms every requested group.
No rank-first or instrument-order tie breaking is used.

Each factor result reports the stock count, return count, distinct factor-value
count, formed-group count, every group size, and valid-grouping fraction. The
ten-stock pilot illustrates why this matters:

| Selection factor | Holding-window dates | Valid grouping dates | Fraction | Median stocks / returns | Median distinct values | Median groups | Group-size range |
|---|---:|---:|---:|---:|---:|---:|---:|
| `alpha101.alpha003` | 500 | 0 | 0.000 | 10 / 10 | 3 | 0 | unavailable |
| Fixed candidate | 500 | 446 | 0.892 | 10 / 10 | 10 | 5 | 1–3 |

The parent therefore retains predictive Rank IC but has no valid five-quantile
portfolio metrics. Gates were not relaxed to create groups.

## Benchmark semantics

No genuine benchmark is configured for the US pilot. Canonical
`benchmark_*` and long-only benchmark-relative metrics are therefore missing,
and `benchmark_source` is `unavailable`. The equal-weight return of executable
pilot stocks is reported separately as
`universe_reference_*`; it is not SPY or a market index.

For a future external benchmark, the existing loader can supply
`benchmark_open`. The evaluator then computes the benchmark over the same
`t+1` open to `t+2` open period and uses 252 daily periods for annualization.
A dollar-neutral long-short portfolio uses zero-return cash as its reference;
its `net_excess_ann_return` therefore equals its net annualized return. The
long-only portfolio uses the external benchmark when one is actually present.

## Frozen-panel comparison

Predictive selection results are unchanged from Phase 3B1. Portfolio results
change because they now represent one-session next-open holdings:

| Fixed-candidate selection metric | Legacy overlapping-label diagnostic | Corrected next-open daily |
|---|---:|---:|
| Rank IC | 0.0484865 | 0.0484865 |
| ICIR | 0.1563462 | 0.1563462 |
| Net annualized return | 2.011781 | -0.116347 |
| Net excess annualized return | -0.381865 | -0.116347 |
| Net Sharpe | 2.499010 | -0.373017 |
| Mean turnover | 0.623082 | 0.666458 |
| Mean cost per period | 6.23082 bps | 6.66458 bps |
| Reference/excess | Equal-weight five-session label; non-executable | Cash for long-short; no external equity benchmark |

The corrected long-only net annualized return is `0.218084`; its benchmark
excess is unavailable. The executable-universe reference annualized return is
`0.397191`. These ten-stock values remain engineering diagnostics. The existing
broad research gate still records the fixed candidate as `research_keep`; no
threshold or decision policy changed.

Offline verification completed with all 32 repository tests passing. The
isolated fixed-candidate path completed from seed through evaluation, decision,
search-state update, and archive. The frozen panel checksum remains
`9985f004a46d67b73d3e20478456d5f0e4d671061f45d1abda771478dbc8839b`.

## Research protocol

The current search window is 2023-01-03 through 2023-12-29. Selection is
2024-01-02 through 2025-12-31. Selection metrics drive keep/drop and search
state, so repeated use makes selection adaptive validation rather than a fresh
out-of-sample test. Both periods and their results have already been inspected.

A future final OOS interval must be dated and recorded in the research config
as `evaluation_protocol.final_oos.start` and `.end` before its data or metrics
are inspected. Its universe, factor set, cost model, benchmark, horizon,
decision prohibition, and allowed number of evaluations must be frozen at the
same time. It should remain review-only and excluded from parent selection,
promotion, prompt feedback, and threshold tuning. Phase 3B2 does not select or
inspect such a period.

## Remaining limitations before expansion

- Ten stocks often provide only two names per requested group and the parent
  forms no valid five-group dates. A 300-stock dry run must recheck group
  coverage rather than assume it.
- Open prices indicate an available bar, not guaranteed real-world fill
  capacity. There are no spreads, auction participation limits, borrow costs,
  short availability, market impact, or volume participation constraints.
- The panel is split-adjusted but excludes dividend and delisting payoffs.
- A genuine aligned total-return benchmark is unavailable.
- Missing bars lack suspension/error reason codes; the conservative evaluator
  leaves affected holding periods missing.
