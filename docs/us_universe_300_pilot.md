# US 300-stock survivor-conditioned pilot

Phase 3B3 expands the engineering panel and runs only four expressions fixed in
advance. It does not create a point-in-time historical universe, a final OOS
sample, or a publication-quality backtest. No LLM, trading, or automatic
promotion was used.

## Frozen universe

`config/us_universe_300.json` was frozen before factor evaluation from the
Alpaca active US-equity asset snapshot retrieved at
`2026-11-30T21:44:27.797969Z`. The rule requires:

- exchange `NASDAQ`, `NYSE`, or `AMEX`;
- active, tradable, marginable, shortable, fractionable, and easy-to-borrow;
- Alpaca `has_options` attribute and a one-to-five-letter ticker; and
- no name pattern identifying an ETF, ETN, preferred, warrant, right, unit,
  depositary receipt, partnership, SPAC, note, or similar non-target security.

The remaining 2,908 records are ordered by
`sha256("alpharefinery-us300-v1" | asset UUID | symbol)` and the first 300 are
selected: 157 NYSE, 132 NASDAQ, and 11 AMEX. The hash order avoids selecting on
factor results or later data completeness. The manifest records every selected
symbol, current name, exchange, Alpaca UUID, flags, rule, snapshot checksum,
and selection rank. Its SHA-256 is
`dc6d77a8b29fae58fd10b68876309a19718fb0414eb7f5ce8f38d65c2e69ce35`.

This is a **survivor-conditioned current snapshot**. Alpaca provides no
reliable common-stock, domicile, or sector taxonomy in this response, so the
name exclusions are conservative but imperfect and sector breadth is not
verified. Bars are requested by current ticker, not asset UUID. Effective-dated
identity and ticker reuse are unavailable; histories such as current `PRME`
and `LION` contain long, discontinuous pre-current-name segments that strongly
suggest ticker-identity ambiguity. These rows were retained and flagged rather
than silently remapped.

## Data snapshot and validation

The separate local panel is
`data/us/alpaca_sip_daily_us300_2018_2025.parquet`. It uses Alpaca SIP daily
bars, provider-supplied split adjustment, and the canonical
`(datetime, instrument)` index with `open, high, low, close, volume, vwap`.
The original ten-stock file remains unchanged at checksum
`9985f004a46d67b73d3e20478456d5f0e4d671061f45d1abda771478dbc8839b`.

| Item | Result |
|---|---:|
| Requested period | 2018-01-01 to 2025-12-31 |
| Official Alpaca exchange sessions | 2,011 |
| Entirely missing / unexpected sessions | 0 / 0 |
| Requested / observed symbols | 300 / 292 |
| Rows | 516,966 |
| Parquet size | 12,873,696 bytes (12.28 MiB) |
| Panel SHA-256 | `3239598eda4a9dbecdeb8f89f62d53855f2275be2df0dfe7d46054cd89eb7604` |
| Duplicate index rows / missing required values | 0 / 0 |
| Daily stock count, min / median / max | 215 / 270 / 292 |
| Stock-specific missing sessions inside observed spans | 5,545 |
| Symbols with missing sessions inside their observed span | 29 |
| Bars rejected for nonpositive provider VWAP | 4,614 |
| Absolute close moves at least 50% | 92 |
| High/low ratios at least 1.5 | 201 |

The eight current symbols with no bar before the requested end are `AVEX`,
`BXDC`, `CSQR`, `MAIR`, `MBGL`, `MFP`, `SHAZ`, and `YSS`. They remain in the
frozen manifest and are not replaced. Of the 292 observed names, 227 first
appear during 2018, while 57 first appear in 2019–2025. A first observation is
not assumed to be an IPO date because listing status and identifier history are
not available.

All 4,614 rejected rows had `vwap=0`; their otherwise present OHLC values were
not used because the canonical six-field row would be invalid. The entire row
was removed and recorded as missing. No price, VWAP, return, or session was
filled. The local metadata and validation JSON retain batch results, all
missing dates by symbol, rejected-row examples, and anomaly examples.

The anomaly scan does not edit source values. A clear unresolved example is
`UBS` on 2022-08-30: Alpaca reports low `0.9242` between surrounding prices
near 16, producing a high/low ratio of 17.46. Large moves such as `BHVN` on
2022-10-04 can also reflect non-split corporate events. Split adjustment does
not provide dividend, spin-off, merger, or delisting returns.

## Frozen evaluation protocol

`config/us_research_300_pilot.yaml` fixed the following windows before any
factor result was inspected:

- development search: 2018-01-02 through 2020-12-31;
- adaptive selection: 2021-01-04 through 2025-12-31; and
- final OOS: unconfigured and uninspected.

The evaluator uses a five-common-session close-to-close predictive label and
the Phase 3B2 next-open portfolio convention. BaoStock filters, inferred market
capitalization, proxy exposures, and neutralization are disabled. The archive
is isolated under `artifacts/us_research_300_pilot/`; automatic promotion is
false.

Only these frozen expressions were run:

1. `alpha101.alpha003`: `-corr(rank(open), rank(volume), 10)`
2. Phase 2 fixed: `neg(ts_corr(cs_rank(div(open, delay(close, 1))), cs_rank(volume), 10))`
3. Phase 2E gap: `neg(ts_corr(cs_rank(div(open, add(delay(close, 1), 1e-12))), cs_rank(volume), 10))`
4. Phase 2E mean-3: `neg(ts_corr(cs_rank(div(open, add(ts_mean(delay(close, 1), 3), 1e-12))), cs_rank(volume), 10))`

## Predictive results

ICIR is the unannualized mean daily cross-sectional Rank IC divided by its
sample standard deviation.

| Factor | Search valid dates and effective period | Search IC / ICIR | Selection valid dates and effective period | Selection IC / ICIR |
|---|---|---:|---|---:|
| Parent | 742, 2018-01-16–2020-12-23 | 0.002993 / 0.043194 | 1,250, 2021-01-04–2025-12-23 | 0.000681 / 0.010402 |
| Phase 2 fixed | 741, 2018-01-17–2020-12-23 | 0.003033 / 0.041580 | 1,250, 2021-01-04–2025-12-23 | 0.008568 / 0.133271 |
| Phase 2E gap | 741, 2018-01-17–2020-12-23 | 0.003113 / 0.042729 | 1,250, 2021-01-04–2025-12-23 | 0.008661 / 0.134773 |
| Phase 2E mean-3 | 739, 2018-01-19–2020-12-23 | 0.002479 / 0.032484 | 1,250, 2021-01-04–2025-12-23 | 0.005465 / 0.081843 |

The last five sessions of each stage have no predictive label by construction.
Early search dates also reflect rolling warm-up and sparse bars. Selection
factor coverage is complete on its evaluated rows, with median 273 and minimum
247 valid stocks per date.

## Quantiles, portfolio coverage, and decisions

All 1,253 selection holding-window dates form five groups without tie breaking.

| Factor | Median valid stocks | Median distinct values | Group-size range | Grouping success | Parent correlation | Recorded decision |
|---|---:|---:|---:|---:|---:|---|
| Parent | 273 | 270 | 44–68 | 1,253 / 1,253 | — | `parent` |
| Phase 2 fixed | 273 | 272 | 48–59 | 1,253 / 1,253 | 0.1707 | `research_keep` |
| Phase 2E gap | 273 | 272 | 48–59 | 1,253 / 1,253 | 0.1707 | `research_keep` |
| Phase 2E mean-3 | 273 | 272 | 49–59 | 1,253 / 1,253 | 0.3827 | `research_keep` |

The two one-day-gap candidates have flattened selection factor correlation
`0.99946`. This is a soft family-redundancy condition, although the unchanged
broad decision gate still records both as keeps because they improve parent
metrics. No gate or policy was changed and no keep was promoted.

The corrected portfolio path is not valid for the full selection stage. Every
factor selects `KEN` on signal date 2021-02-03 for entry 2021-02-04, but its
2021-02-05 exit open is missing. As defined in Phase 3B2, the holding return,
turnover, and cost are missing and the later portfolio state remains unknown.
Only 21 of 1,253 holding periods, from 2021-01-04 through 2021-02-02, have PnL.

| Factor | Valid PnL dates | Net annualized return* | Net Sharpe* | Mean turnover* | Mean cost* |
|---|---:|---:|---:|---:|---:|
| Parent | 21 / 1,253 | -0.2391 | -1.6573 | 0.5972 | 5.97 bps |
| Phase 2 fixed | 21 / 1,253 | 0.0039 | 0.0986 | 0.5825 | 5.82 bps |
| Phase 2E gap | 21 / 1,253 | -0.0812 | -0.4727 | 0.5779 | 5.78 bps |
| Phase 2E mean-3 | 21 / 1,253 | 0.1648 | 1.1877 | 0.5556 | 5.56 bps |

\*These metrics summarize only the 21-date effective period. They are not
full-2021–2025 performance and should not support the keep decisions. Search
PnL is similarly truncated: parent has 10 dates and the candidates 9, 9, and 7
before missing `CBAN`/`BV` exits on 2018-02-01. The genuine benchmark remains
unavailable; `universe_reference_*` is an internal equal-weight diagnostic and
is not SPY or a market index.

## Ten-stock comparison

A current-code recomputation on the frozen ten-stock selection window
(2024–2025) gives the following predictive comparison. The different dates and
survivor samples prevent causal or OOS interpretation.

| Factor | 10-stock IC / ICIR | Expanded IC / ICIR | 10-stock grouping | Expanded grouping |
|---|---:|---:|---:|---:|
| Parent | 0.014217 / 0.042039 | 0.000681 / 0.010402 | 0.000 | 1.000 |
| Phase 2 fixed | 0.048487 / 0.156346 | 0.008568 / 0.133271 | 0.892 | 1.000 |
| Phase 2E gap | 0.049024 / 0.158209 | 0.008661 / 0.134773 | 0.892 | 1.000 |
| Phase 2E mean-3 | 0.039681 / 0.128167 | 0.005465 / 0.081843 | 0.890 | 1.000 |

The larger cross-section solves the five-quantile formation problem but exposes
the portfolio state's sensitivity to one missing selected exit.

## Scalability and reproduction

| Measurement | Result |
|---|---:|
| Twelve market-data batches | 59 HTTP requests |
| Trading-calendar request | 1 |
| Download duration | 12.54 s |
| Factor computation, per factor/window | 0.14–0.25 s |
| Backtest/evaluation, per factor/window | 4.08–7.53 s |
| Full two-window evaluation, reports, and archive | 48.44 s |
| Peak process RSS | 717,946,880 bytes (684.7 MiB) |

The measured bottleneck is the per-factor evaluation/backtest loop rather than
expression computation or Parquet size. No optimization or new infrastructure
is introduced in this phase.

Reproduction commands:

```bash
.venv/bin/python scripts/us_universe_300_pilot.py freeze
.venv/bin/python scripts/us_universe_300_pilot.py download
.venv/bin/python scripts/us_universe_300_pilot.py audit
.venv/bin/python scripts/us_research_pilot.py --config config/us_research_300_pilot.yaml
/opt/anaconda3/bin/python -m pytest -q
```

The committed manifest makes the selected universe reproducible. Re-running
`freeze` at a later date intentionally creates a different current snapshot;
do not overwrite the frozen manifest for baseline reproduction. Credentials,
the Parquet/JSON data snapshot, archive, and run artifacts remain ignored by
Git.

## Remaining limitations

- Current-survivor selection, current ticker mapping, ticker reuse, foreign
  listings, and missing delisting payoffs prevent historical market claims.
- The security-type filter and sector breadth cannot be fully verified from
  Alpaca metadata.
- Zero-VWAP rows and source anomalies materially reduce some symbol histories;
  suspension, IPO, bad tick, and identity causes are not classified.
- Split-adjusted bars omit dividends and non-split terminal/corporate-action
  payoffs. The label is a price return, not total return.
- A missing selected exit permanently truncates corrected portfolio metrics.
  A defensible recovery rule needs trading-status or corporate-event evidence;
  none is fabricated here.
- Selection is adaptive and already inspected. No final OOS interval is
  configured, and these results remain engineering diagnostics.
