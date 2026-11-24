# US temporal integrity

Phase 3B1 defines the following semantics for daily US factor evaluation. The
frozen pilot panel and factor formulas are unchanged.

## Session and label semantics

The common observed-session grid is the sorted union of dates present in the
panel. A weekend or exchange holiday is absent from that grid and does not
consume a horizon step. If a date is present for any instrument but absent for
another, the latter is a stock-specific missing bar. That bar remains missing;
prices and returns are never forward-filled.

Callers with an authoritative exchange calendar may pass its sessions to
`make_forward_return`. This also exposes an all-universe outage: the expected
session remains on the grid with missing bars. Without such a calendar, a date
absent for every pilot symbol cannot be distinguished from a true exchange
holiday. The current research pipeline uses the panel's common observed grid.

For horizon `h=5`, the statistical label at observed session `t` is

```text
close[t + 5 common sessions] / close[t] - 1
```

Both endpoint bars must exist for the instrument. The label is `NaN` when
either endpoint is missing. The evaluation stage end is a hard information
boundary: labels whose target close lies after that end are also `NaN`.
Consequently, search labels cannot use selection-period prices.

This is a predictive close-to-close label known only in hindsight. A signal
computed from a completed daily bar cannot be entered at that same close, so
these labels and the existing portfolio diagnostics are not evidence of an
executable trading return. Phase 3B1 does not add a portfolio backtest engine.

## Factor window semantics

Each stage loads all panel history through that stage's end, computes rolling
factors once, and then slices factor values to the stage start and end. Thus a
selection factor may use observations before selection as past-only warm-up.
No observations after the stage end are loaded for either factor computation
or labels. Metrics, redundancy checks, reports, and decisions remain scoped to
the designated stage.

## Regression evidence

`tests/test_temporal_integrity.py` deterministically checks:

- a weekend/non-session gap does not count as a session;
- an expected session supplied by a calendar is not silently skipped when all
  bars are absent;
- a stock-specific missing target bar produces a missing label;
- rolling warm-up crosses a stage start using only earlier observations;
- labels stop five sessions before a stage end and do not change when prices
  after that end are mutated; and
- derived one-session returns do not bridge a stock-specific missing bar.

All 26 repository tests pass. The frozen-panel fixed-factor command also
passes with 564 daily Rank IC observations, mean Rank IC `0.0193171167`, and
ICIR `0.0578906350`, matching US Pilot Baseline v1.

The isolated fixed-candidate research path completed from seed through archive.
The changed selection results are expected because rolling factors now retain
past warm-up:

| Selection metric | Before | Phase 3B1 |
|---|---:|---:|
| Parent valid Rank IC dates | 497 | 497 |
| Parent Rank IC / ICIR | 0.0141779 / 0.0417698 | 0.0142168 / 0.0420395 |
| Candidate valid Rank IC dates | 488 | 497 |
| Candidate Rank IC / ICIR | 0.0543681 / 0.1756870 | 0.0484865 / 0.1563462 |
| Candidate non-null factor rows | 4,930 | 5,020 |

The candidate gains the first nine selection sessions that previously lost its
10-session rolling warm-up. The parent count is unchanged, but its first nine
values now use actual prior history instead of boundary-reset partial-window
behavior. Search begins at the first panel date, so its counts and metrics are
unchanged: parent 245 IC dates and candidate 236 IC dates. In both stages the
last five sessions have no label by construction.

## Remaining limitations

- The frozen panel does not carry an exchange-calendar identifier or per-bar
  trading-status flags. Detecting all-universe outages requires an authoritative
  calendar supplied by a future data capability phase.
- Stock suspensions and data errors both appear as missing stock bars; Phase
  3B1 preserves the missingness but does not classify its cause.
- The existing portfolio metrics still reuse overlapping five-session labels;
  Phase 3B2 retains these as named legacy diagnostics and adds corrected
  next-open daily portfolio metrics.
- The ten-stock survivor-conditioned pilot remains too small for research
  claims. No final out-of-sample stage is configured.
