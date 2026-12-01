# US research portfolio mark-to-market follow-up

Based on `69eac24`, the existing `next_open_daily` evaluator now maintains a
continuous research portfolio when an execution open is temporarily missing.
This is a **simplified research-level mark-to-market estimate**. It is not an
executable backtest or a total-return record.

## Semantics

- A complete daily factor at session `t` still targets the open of `t+1`, with
  one-session PnL measured through the open of `t+2`.
- An observed positive-volume open is an execution price. A missing execution
  price prevents opening, closing, or resizing that instrument.
- An existing untradable position keeps its exposure. Its valuation uses the
  last valid execution open from the same instrument history; valuation never
  backfills. Other tradable positions use the remaining long/short budget.
- Turnover is one half of executed weight changes. Cost remains
  `turnover * cost_bps / 10,000`; a frozen position has zero executed change.
- Only the local valuation-open matrix is forward-filled. Factor inputs,
  volume, VWAP, closes, predictive labels, and source data are unchanged.
- The reliability_v2 panel has already removed known pre-identity histories.
  Therefore valuation cannot carry through the PRME, LION, BV, CAI, WLTH, or
  BHVN identity boundaries documented in `docs/us_research_reliability.md`.
- Initial factor warm-up is `pre_investment_warmup`. It is excluded from
  expected portfolio periods rather than counted as a failure.
- Missing all historical valuation evidence or a nonpositive portfolio value
  still invalidates state. A stale terminal holding is reported and is never
  assigned a payoff or assumed liquidation.

Stale frequency below is the fraction of expected holding periods with at
least one stale-valued held instrument. Frozen exposure is the absolute
long-short weight that could not trade at the entry open.

## Frozen evaluation

The dataset remains
`data/us/alpaca_sip_daily_us300_2018_2025_reliability_v2.parquet`, SHA-256
`35f3232d3a465ae5b8b9d2d0b812bc4589c35cae1bc99bb98009f754cde3b419`.
The four expressions, search window (2018-01-02–2020-12-31), selection window
(2021-01-04–2025-12-31), five-session predictive label, 10 bps cost, grouping,
and research gates are unchanged. Final OOS remains unconfigured.

Search has 754 possible open-to-open windows. The parent/C1/C2/C3 factor
warm-ups are 9/10/10/12 sessions, leaving 745/744/744/742 expected invested
periods. Every expected period has portfolio PnL.

| Search factor | Net ann. return | Net Sharpe | Turnover | Stale dates / expected | Max stale | Mean / max frozen exposure | Terminal issue |
|---|---:|---:|---:|---:|---:|---:|---|
| Parent | -0.1292 | -1.0010 | 0.5616 | 244 / 745 | 6 | 0.0051 / 0.0463 | None |
| C1 gap | -0.1422 | -1.2045 | 0.5434 | 428 / 744 | 190 | 0.0119 / 0.0660 | OBE frozen, 0.0222 exposure |
| C2 epsilon gap | -0.1397 | -1.1779 | 0.5394 | 643 / 744 | 500 | 0.0271 / 0.0870 | OBE frozen, 0.0221 exposure |
| C3 mean-3 gap | -0.1038 | -0.7955 | 0.5099 | 266 / 742 | 7 | 0.0057 / 0.0688 | None |

The long OBE stale spells materially weaken the search-window estimates. C1
and C2 end with OBE still untradeable; the evaluator leaves the position open,
reports the frozen exposure, and does not book liquidation proceeds or costs.

Selection has 1,253 expected periods and no warm-up inside the stage. Every
factor has 1,253 valid daily PnL observations and no terminal untradeable
position.

| Selection factor | Rank IC / ICIR | Net ann. return | Net Sharpe | Turnover / cost | Stale dates | Max stale | Mean / max frozen exposure | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Parent | 0.00069 / 0.01052 | -0.1312 | -1.3260 | 0.5626 / 5.63 bps | 95 (7.58%) | 5 | 0.00089 / 0.03737 | Parent |
| C1 gap | 0.00848 / 0.13181 | -0.1088 | -1.1120 | 0.5497 / 5.50 bps | 95 (7.58%) | 5 | 0.00083 / 0.02017 | research_keep |
| C2 epsilon gap | 0.00854 / 0.13269 | -0.0972 | -0.9841 | 0.5487 / 5.49 bps | 100 (7.98%) | 5 | 0.00087 / 0.02016 | research_keep |
| C3 mean-3 gap | 0.00532 / 0.07932 | -0.1153 | -1.1357 | 0.5054 / 5.05 bps | 57 (4.55%) | 5 | 0.00050 / 0.02014 | research_keep |

The keep results follow the existing broad gate; no threshold, score, memory,
formula, registry, or search policy changed. All portfolio estimates are
negative-Sharpe engineering diagnostics and the selection period is already
adaptive. They are not promotion evidence.

The final isolated run is
`artifacts/us_research_reliability_mtm_verified/runs/20261201_042642_open_volume_correlation/`.
It records one run, three candidates, four evaluations, three lineage edges,
three admitted research branches, zero promotion, and no LLM call.

## Verification and limitations

Deterministic tests verify that a missing or zero-volume execution open uses a
stale valuation without a fill, preserves the frozen weight, charges turnover
and cost only on tradable changes, and resumes normal rebalancing after price
recovery. The warm-up fixture verifies the pre-investment classification.
The unresolved-state fixture also confirms that a nonpositive portfolio value
still invalidates state and masks canonical metrics. The full offline suite
passes: **41 passed**.

No raw dataset was modified or downloaded. The model omits dividends,
delisting payoffs, spreads, borrow, auction capacity, and impact. A last traded
price can remain economically stale for a long time, as OBE demonstrates.
Open terminal positions are reported rather than liquidated. The results are
continuous accounting estimates for factor research, not proof that the
portfolio could have been executed.
