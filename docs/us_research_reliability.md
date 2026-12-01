# US data and evaluation reliability — Phase 3B4

> Follow-up: commit after `69eac24` replaces permanent invalidation with the
> research-level stale-price valuation policy documented in
> `docs/us_portfolio_mark_to_market.md`. The original evidence and partial-run
> results below remain the pre-fix baseline.

The data repair and feedback safeguards are verified. Continuous portfolio
accounting remains **blocked**: selection still has only 21/1,253 valid holding
periods. All three candidates are `research_drop`; no multi-round research,
LLM request, trading, or promotion was started. These are engineering diagnostics.

## Source evidence and missing exits

The Phase 3B3 cache already contained the CBAN/BV rejected rows. A bounded
Alpaca SIP/split requery covered the 30 symbols with cached missing/rejected
observations over the original 2018–2025 range, plus UBS on August 29–31, 2022.
It made **7 HTTP requests, zero retries**, at `2026-11-30T22:44:22Z`; no new
constituent or calendar download was used. All 4,614 rejected rows were
recovered, and overlapping frozen observations had **zero revisions**.

| Missing exit | Source OHLC (all four equal) | Volume / trade count / VWAP | Verified cause |
|---|---:|---|---|
| KEN 2021-02-05 | 28.50 | 0 / 0 / 0 | Present source bar, rejected by old VWAP check |
| CBAN 2018-02-01 | 14.35 | 0 / 0 / 0 | Same; source bar is not evidence of an executable open |
| BV 2018-02-01 | 5.475 | 0 / 0 / 0 | Same, plus pre-BrightView identity contamination |

All 4,614 recovered rows have zero volume and trade count. Their positive,
internally consistent OHLC values pass arithmetic checks; this does **not**
establish a traded price or explain whether the source used stale placeholders.
No suspension cause is proven. Alpaca's [bar-construction FAQ](https://docs.alpaca.markets/us/docs/market-data-faq)
describes trade eligibility and no-bar cases, but does not resolve these legacy
zero-trade daily bars. No prices or fills were invented.

The independent-field path retains source OHLCV and sets invalid VWAP to NaN
(nonfinite, nonpositive, or outside low/high). Invalid OHLC or volume still
rejects the row. The default strict validator is unchanged. Nullable VWAP
survives Parquet and the existing expression engine; VWAP arithmetic and
rolling operations propagate the missing observations in regression fixtures.
Predictive labels remain provider-price diagnostics, including retained
zero-volume indicative prices; they are not verified transaction returns.
The next-open evaluator masks opens without positive finite daily volume.
This is a retrospective check that an execution price is evidenced, not a
promise that daily volume is known at the opening auction.

## Targeted quarantine

Exclusions are determined from identity/source evidence, before re-evaluation;
no factor-performance rule or constituent replacement is used. The original
panel and a separate quarantine Parquet preserve the evidence. The following
counts include restored zero-VWAP rows.

| Symbol | Quarantined interval | Rows | Evidence / interpretation |
|---|---|---:|---|
| PRME | Before 2022-10-20 | 1,209 | [Prime Medicine IPO](https://investors.primemedicine.com/news-releases/news-release-details/prime-medicine-announces-pricing-upsized-initial-public-offering); earlier records cannot be assumed to be this issuer |
| LION | Before 2025-05-07 | 1,846 | [Fidelity Southern LION merger in 2019](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-95), [Nasdaq studio launch in 2024](https://investors.lionsgate.com/news-events/news/news-details/2024/Lionsgate-Studios-to-Launch-Tuesday-May-14/default.aspx), and [new NYSE LION in 2025](https://www.sec.gov/Archives/edgar/data/2006191/000119312525114634/d944901dex991.htm). The 2024–2025 predecessor conversion is also quarantined because its adjustment continuity was not verified |
| BV | Before 2018-06-28 | 123 | [BrightView IPO](https://www.brightview.com/resources/press-release/brightview-announces-pricing-initial-public-offering); January/February cannot represent this public listing |
| CAI | Before 2025-06-18 | 981 | Already-flagged discontinuous history; [Caris 10-K](https://www.sec.gov/Archives/edgar/data/2019410/000201941026000016/cai-20251231.htm) establishes current issuer's trading start |
| WLTH | Before 2025-12-12 | 442 | Already-flagged discontinuous history; [Wealthfront IPO](https://ir.wealthfront.com/news-releases/news-release-details/wealthfront-announces-pricing-initial-public-offering) establishes the boundary |
| BHVN | Before 2022-10-04 | 1,197 | Already-flagged 151.8→8.3 close discontinuity; [new Biohaven launch](https://ir.biohaven.com/news-releases/news-release-details/biohaven-ltd-reports-third-quarter-2022-financial-results-and) confirms separate entity, not an ordinary split return |
| UBS | 2022-08-30 only | 1 | Requery confirms low 0.9242 versus open/high/close 16.12/16.14/15.95; unresolved source anomaly, not a verified correction |

The LION cutoff is deliberately conservative: Nasdaq's [corporate-action notice](https://classic.nasdaqtrader.com/TraderNews.aspx?id=ECA2025-230)
specifies 0.989632 new shares per predecessor share. A split-only series is not
assumed to encode that conversion. Earlier same-ticker segments are never
spliced into the current identity. This is a targeted audit, not a security master.

## Snapshot and field coverage

| Measure | Frozen Phase 3B3 | Separate reliability v2 |
|---|---:|---:|
| Manifest / observed symbols | 300 / 292 | 300 / 292 |
| Exchange sessions / wholly missing sessions | 2,011 / 0 | 2,011 / 0 |
| Rows | 516,966 | 515,781 |
| Daily stock count min / median / max | 215 / 270 / 292 | 214 / 268 / 292 |
| Within-span missing sessions | 5,545 | 1 (quarantined UBS date) |
| Missing OHLC / volume values in retained rows | 0 / 0 | 0 / 0 |
| Missing VWAP / zero-volume retained rows | 0 / 0 | 2,472 / 2,472 |
| Restored rows, before quarantine | — | 4,614 |
| Identity/anomaly quarantine | Flagged only | 5,799 |

Rows reconcile as `516966 + 4614 - 5799 = 515781`. The reduction in within-span
missingness partly reflects removing invalid early identities; it does not
mean execution coverage is now complete. The same eight absent symbols remain
in the manifest. UBS is removed as a whole suspect bar; its low is not corrected.

Frozen checksums were reverified:

- Original ten-stock panel: `9985f004a46d67b73d3e20478456d5f0e4d671061f45d1abda771478dbc8839b`.
- Phase 3B3 panel: `3239598eda4a9dbecdeb8f89f62d53855f2275be2df0dfe7d46054cd89eb7604`.
- Manifest: `dc6d77a8b29fae58fd10b68876309a19718fb0414eb7f5ce8f38d65c2e69ce35`.
- New `data/us/alpaca_sip_daily_us300_2018_2025_reliability_v2.parquet`: `35f3232d3a465ae5b8b9d2d0b812bc4589c35cae1bc99bb98009f754cde3b419`.
- Raw repair cache `data/us/us300_reliability_source.parquet`: `c532f46dd386ae58f4b77293600dd2d1a039249f89a41373f2d6d9b4dedf07c9`.

## Evaluation validity contract

The original windows and four expressions are unchanged in
`config/us_research_reliability.yaml`: search 2018-01-02–2020-12-31; selection
2021-01-04–2025-12-31; final OOS unconfigured/uninspected. P is alpha003; C1,
C2, C3 are respectively the frozen Phase 2 gap, Phase 2E epsilon gap, and
Phase 2E mean-3 gap expressions from `config/us_research_300_pilot.yaml`.
Past-only warm-up and stage-bounded five-session Rank IC remain unchanged.

Expected holding periods are stage sessions minus two: **754 search / 1,253
selection**. This denominator includes initial factor warm-up dates where no
portfolio can be formed. Full-window portfolio metrics require every expected
holding period to have valid PnL and no invalidated state; no coverage threshold
is relaxed. Reported effective dates below are actual entry-to-exit dates,
not signal dates. State remains unknown after any required exit is unavailable.

Incomplete results keep `partial_*` metrics in audit CSVs and
`partial_portfolio_diagnostics` in returned results. Canonical return, Sharpe,
turnover, cost and portfolio-group performance fields become NaN. Predictive
IC, grouping coverage and redundancy remain available separately. The
evaluation validity guard records `research_drop` and also prevents the
broad-stage keep-floor fallback from rescuing invalid input. No winner
threshold, search score formula, memory algorithm, or factor formula changed.
Archive canonical metrics become SQL NULL; prompt and memory consumers select
those canonical fields, not `partial_*` or `legacy_*`. The legacy overlapping
five-session results remain explicitly non-executable diagnostics.

Historical Phase 3B3 artifacts/archive are unchanged; their old keep decisions
are not reliable portfolio evidence and must not seed further research. The
new config uses an isolated archive. No genuine equity benchmark is added:
`universe_reference_*` remains an internal reference, and long-short excess
uses cash. Selection has already been used adaptively and is not final OOS.

## Verified four-expression results

Final offline run: `20261130_224913_open_volume_correlation`; machine-readable summary:
`artifacts/us_research_reliability_verified/runs/20261130_224913_open_volume_correlation/us_pipeline_summary.json`. Before values come from the untouched Phase 3B3 run
`20261130_215155_open_volume_correlation`.

| Stage / factor | Rank IC before → after | ICIR before → after | Valid IC dates before → after | Group dates before → after | PnL periods before → after |
|---|---|---|---|---|---|
| search / P | 0.002993 → 0.001783 | 0.043194 → 0.025316 | 742 → 742 | 745 → 745 | 10 → 0 |
| search / C1 | 0.003033 → 0.002476 | 0.041580 → 0.034105 | 741 → 741 | 744 → 744 | 9 → 0 |
| search / C2 | 0.003113 → 0.002538 | 0.042729 → 0.035021 | 741 → 741 | 744 → 744 | 9 → 0 |
| search / C3 | 0.002479 → 0.002279 | 0.032484 → 0.029295 | 739 → 739 | 742 → 742 | 7 → 1 |
| selection / P | 0.000681 → 0.000694 | 0.010402 → 0.010517 | 1250 → 1250 | 1253 → 1253 | 21 → 21 |
| selection / C1 | 0.008568 → 0.008480 | 0.133271 → 0.131807 | 1250 → 1250 | 1253 → 1253 | 21 → 21 |
| selection / C2 | 0.008661 → 0.008535 | 0.134773 → 0.132687 | 1250 → 1250 | 1253 → 1253 | 21 → 21 |
| selection / C3 | 0.005465 → 0.005316 | 0.081843 → 0.079320 | 1250 → 1250 | 1253 → 1253 | 21 → 21 |

Grouping fractions are unchanged: P/C1/C2/C3 search = 745/754, 744/754,
744/754, 742/754; selection = 1,253/1,253 for each. Selection median executable
stock count changes 273→272; median distinct values P = 270→266, candidates
= 272→272. New selection group sizes are P 40–68, C1 48–59, C2/C3 49–59.
No ties are split. IC observation counts are unchanged; values move because
cross-sections, ranks, source-price coverage and identity histories change.

| Stage / factor | Valid / expected | Effective entry → final exit | First invalid signal → entry → exit | Instrument |
|---|---|---|---|---|
| search / P | 0 / 754 | none → none | 2018-01-16 → 2018-01-17 → 2018-01-18 | KEN |
| search / C1 | 0 / 754 | none → none | 2018-01-17 → 2018-01-18 → 2018-01-19 | ACEL |
| search / C2 | 0 / 754 | none → none | 2018-01-17 → 2018-01-18 → 2018-01-19 | ACEL |
| search / C3 | 1 / 754 | 2018-01-22 → 2018-01-23 | 2018-01-22 → 2018-01-23 → 2018-01-24 | ACEL |
| selection / P | 21 / 1253 | 2021-01-05 → 2021-02-04 | 2021-02-03 → 2021-02-04 → 2021-02-05 | KEN |
| selection / C1 | 21 / 1253 | 2021-01-05 → 2021-02-04 | 2021-02-03 → 2021-02-04 → 2021-02-05 | KEN |
| selection / C2 | 21 / 1253 | 2021-01-05 → 2021-02-04 | 2021-02-03 → 2021-02-04 → 2021-02-05 | KEN |
| selection / C3 | 21 / 1253 | 2021-01-05 → 2021-02-04 | 2021-02-03 → 2021-02-04 → 2021-02-05 | KEN |

Every first failure is `missing_selected_exit_open`; KEN/ACEL/CBAN zero-trade
prices are not usable exits. Search now fails earlier because restored price/
volume observations and the identity exclusions change factor ranks and
positions; improved field retention is not improved tradability.

| Selection partial diagnostic (21 periods only) | Net annualized before → after | Net Sharpe before → after | Turnover before → after |
|---|---|---|---|
| P | -0.239092 → -0.240101 | -1.657324 → -1.684414 | 0.597208 → 0.597401 |
| C1 | 0.003889 → -0.136400 | 0.098589 → -0.867185 | 0.582492 → 0.586874 |
| C2 | -0.081152 → -0.184071 | -0.472664 → -1.184383 | 0.577878 → 0.580487 |
| C3 | 0.164796 → 0.050507 | 1.187658 → 0.414909 | 0.555559 → 0.556611 |

These annualizations are retained only for diagnostic comparability. All
canonical portfolio metrics are missing for every factor/window. Search has
no finite partial return for P/C1/C2; C3 has just one period (Sharpe unavailable).

| Selection redundancy | Before | After |
|---|---:|---:|
| C1 vs parent | 0.170669 | 0.171215 |
| C2 vs parent | 0.170670 | 0.171177 |
| C3 vs parent | 0.382680 | 0.382431 |
| C1 vs C2 (separate paired audit) | 0.999453 | 0.999419 |
| C1 vs C3 (separate paired audit) | 0.481591 | 0.481883 |

The paired audit uses the existing pooled Pearson correlation helper
(at most 200,000 aligned points, `random_state=42`). C1/C2 remain near
duplicates. The fresh archive contains no prior family/style references;
`max_family_corr` and style diagnostics are unavailable, not zero redundancy.

All three selection candidates changed from historical `research_keep` to
`research_drop` for incomplete portfolio coverage. Candidate best-node
eligibility is false. Parent remains a baseline/reference row; its inherited
seed eligibility flag is not a claim of valid portfolio performance.
The isolated archive has 1 run, 3 candidates, 4 evaluations and 3 lineage
records; every evaluation has NULL canonical portfolio fields. Search state
records 1 attempt, 0 admitted children, 0 winners, and only the original seed.
Final run duration: 46.48 s; peak process RSS:
796.8 MiB.


## Reproduction and tests

From base commit `d7201bf`, using the existing local raw cache (no network):

```bash
.venv/bin/python scripts/us_universe_300_pilot.py repair \
  --output data/us/us300_reliability_reproduced.parquet \
  --source-cache data/us/us300_reliability_source.parquet
.venv/bin/python scripts/us_universe_300_pilot.py audit \
  --panel data/us/alpaca_sip_daily_us300_2018_2025_reliability_v2.parquet
.venv/bin/python scripts/us_research_pilot.py --config config/us_research_reliability.yaml
/opt/anaconda3/bin/python -m pytest -q
```

Repair refuses an existing output; choose a new path on subsequent runs. A
second offline rebuild reproduced the new panel's exact SHA-256. For a new
independent research rerun, copy the config and use fresh archive/run paths.
Only if the raw cache is absent, `repair --fetch-missing` permits the bounded
read-only refresh (15 HTTP requests maximum, retries disabled); provider
revisions/as-of ticker mapping can change a later source snapshot.

**41 tests passed**, including six new deterministic cases: nullable VWAP
round-trip/expression propagation; strict OHLCV rejection; identity/anomaly
cutoffs; zero-volume entry/exit refusal; partial-metric masking through
decision/fallback/archive/prompt/memory; complete-window metrics preserved.
The partial fixture expects 2/4 valid periods and canonical NaN with finite
partial diagnostics; actual matches. Existing legacy and temporal tests pass.
Runtime warnings from the unchanged legacy annualization of nonpositive NAV
remain in the full pilot run; those diagnostics are not formal performance.

Changes are limited to panel validation, the existing universe script, the
price-panel/evaluation/report bridge, validity admission checks, one isolated
US config, tests, and this report. Data, raw cache, quarantine, credentials,
and runtime artifacts remain Git-ignored.

## Remaining blockers

Zero-trade source rows cannot establish executable exit prices. Reliable
execution/auction or corporate-event evidence is still needed before defining
any recovery rule; no full-period NAV is forced. Retained source-price labels
and the remaining large moves are not certified clean market returns. This
targeted identity audit does not prove all 300 symbol histories; membership
is still survivor-conditioned. Dividends, delisting payoffs, borrow/fill
capacity and an external benchmark remain unavailable. Stop here: no
multi-round LLM research is justified by these portfolio results.
