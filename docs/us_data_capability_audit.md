# AlphaRefinery Phase 3A — US Market Data Capability & Gap Audit

Verification date: **2026-11-23**. Repository: `b33345ad2ce6fde72d191e9dd44c8d13805735a3`.
Evidence labels: **R** = inspected repository/local snapshot; **D** = official documentation; **A** = direct API observation in this audit; **I** = inference/recommendation; **U** = unresolved. This is an audit, not Phase 3B implementation.

## 1. Executive conclusion

**Alpaca is adequate as a daily-price source for a larger research prototype, but Alpaca alone is not a demonstrated solution for a survivorship-aware historical US equity universe.** Its documented assets interface has no historical membership-date query; bar symbol mapping is not a historical universe service. Complete delisted coverage, permanent identity continuity and delisting-return series remain unverified. [D/I: A1–A4]

The smallest practical next step is **Alpaca SIP plus explicitly documented universe metadata and evaluator corrections**, starting at about 300 stocks. Prefer Massive dated reference metadata if affordable and licensed; this improves historical membership without immediately replacing the working bar adapter. For defensible population-level research, prefer institutional **CRSP identities, membership and total returns**, with licensed OHLCV/VWAP supplementation only where necessary. Massive as the sole provider reduces cross-provider joins, but is not automatically equivalent to CRSP. [I]

**Do not resume meaningful multi-round LLM research merely after increasing symbol count.** Session alignment, signal timing, overlapping-return accounting, quantile coverage, and a genuinely untouched final holdout are separate P0 requirements. [R/I]

## 2. Existing AlphaRefinery capabilities

| Area | Verified implementation and remaining assumption |
|---|---|
| Panel/fields | **R:** `contract.py`, `datahub/panel.py`: sorted unique `MultiIndex(datetime, instrument)`; six float fields `open, high, low, close, volume, vwap`. Prices are provider USD/share values; split-adjusted volume is on adjusted share units, not dollars or actual historical share counts. The loader derives `returns` from close percentage changes. No genuine cap, industry, distributions or security-ID series. |
| Dates/identity | **R:** timestamps convert UTC → New York date → timezone-naive midnight. Instruments are uppercase tickers. No security lifecycle, ticker-reuse boundary, currency check or exchange-calendar validation. Adapter does not pin Alpaca `asof`; vendor mapping can therefore depend on query date. |
| Fetch/storage | **R:** `datahub/alpaca.py` uses `alpaca-py`, explicit feed and adjustment, no SIP→IEX fallback. Installed SDK paginates with 10,000-item pages and accumulates results in memory. One Parquet plus JSON checksum/coverage metadata; no restart checkpoint or persisted request/asof/retrieval-time manifest. |
| Quality | **R:** finite positive prices, nonnegative volume, OHLC/VWAP bounds, required fields, sorted unique dates. Missing-symbol download fails. Missing observations are counted relative to the union of observed dates: an absent session across all stocks is invisible; IPOs, suspensions, holidays and delistings are not distinguished. Missing required field values fail rather than being fabricated. Outlier detection exists in the audit script, not the normal validator. |
| Universe | **R:** manually selected ten surviving large stocks, 7,520 rows/752 dates in 2023–2025. No historical eligibility rules. Current assets or today's index constituents would preserve survivorship bias. |
| Labels/alignment | **R:** `eval.make_forward_return` uses per-instrument `shift(-5)`: fifth subsequent **observation**, not guaranteed fifth exchange session on an irregular panel. Loader `pct_change()` also operates on observations, without an explicit missing-value policy. Wide rolling operators use the union date grid. These paths need consistent missing-session treatment. |
| Evaluation/windows | **R:** daily Rank IC and sample-SD ICIR are independently checked in Baseline v1. Window data are sliced before factor/label calculation: warm-up restarts and terminal labels are lost inside each window. Search=2023, selection=2024–2025; no final OOS. Selection decisions update archive/search state, so repeated selection use is adaptive validation, not independent OOS. |
| Portfolio accounting | **R:** vendor `single_factor_backtest.py` groups overlapping five-day labels and compounds them each day. Its benchmark is the equal-weight cross-sectional mean of those labels, even without a benchmark file. Reported excess returns are therefore not SPY-relative executable returns. A CSV benchmark loader exists, but loading it does not replace this portfolio benchmark. |
| Context/exposures | **R:** US config disables BaoStock filters, cap inference, proxy exposures and neutralization. `contract.py` lists benchmark/amount requirements for alpha191 and optional cap context; this pilot cannot support every library factor. `evaluation/preparation.py` can fall back to a legacy BaoStock benchmark if a future expression needs it and that file exists; current family does not exercise that path. |
| Scale/testing | **R:** full Parquet read precedes slicing; per-window reloads, dense matrices, rolling intermediates and candidate/reference series caches consume memory. No 300/1,000/3,000-stock runtime/RAM benchmark. Existing tests cover normalization, round-trip, registry, numerical ties, US switches and prompts; not historical lifecycle, irregular sessions or corporate-action reconciliation. Phase 2E records 20 passing tests; no tests were rerun for this documentation-only audit. |

Repository evidence: [adapter](../factors_store/datahub/alpaca.py), [panel validation](../factors_store/datahub/panel.py), [loader](../factors_store/data.py), [contract](../factors_store/contract.py), [evaluation bridge](../factors_store/eval.py), [window routing](../factors_store/llm_refine/evaluation/window.py), [preparation](../factors_store/llm_refine/evaluation/preparation.py), [portfolio evaluator](../factors_store/_vendor/gpqlib_runtime/evaluation/single_factor_eval/single_factor_backtest.py), [pilot script](../scripts/us_data_pilot.py), [configuration](../config/us_research_pilot.yaml), [tests](../tests/test_us_data.py), [baseline audit](us_pilot_baseline_v1.md), [pipeline limitations](us_research_pipeline.md), [live verification](us_llm_round_2e.md).

Frozen panel SHA-256, independently recomputed: `9985f004a46d67b73d3e20478456d5f0e4d671061f45d1abda771478dbc8839b`. The dataset was only read. [R]

## 3. Alpaca capability and limitation matrix

| Capability | Evidence-backed assessment | Account/access status |
|---|---|---|
| Historical universe | Assets exposes current active/inactive statuses, without a historical-date membership parameter. No documented complete historical eligibility reconstruction found. Inactive assets are not proof of an exhaustive delisted universe. [D/U: A1] | Not queried; completeness unknown. |
| Delisted prices | Historical bars may be addressable by old symbols; availability is different from discovering all former listings. No completeness guarantee or standardized delisting-return series established. [D/U: A2] | No delisted-symbol probes made. |
| Identity/renames | Asset UUID exists; bars `asof` identifies the entity and can map earlier names; `asof=-` disables mapping. Neither proves permanent identity across mergers/reuse or point-in-time membership. [D/U: A1,A2] | Pilot uses tickers, not UUIDs or pinned mapping dates. |
| Adjustments | Current bars docs support raw, split, dividend, spin-off and all; split adjusts prices/volume, dividend and spin-off adjust prices. Pilot uses split only, hence labels exclude cash distributions. [D/R: A2] | Raw/split SIP verified in the bounded check below; other modes untested. |
| Corporate actions | Endpoint includes splits, cash/stock distributions, spin-offs, mergers, name changes, reorganizations and worthless removal. Queries use process-date intervals, and availability delays are explicitly possible. Event presence is not a holding-period payoff/delisting return. [D: A3] | Historical depth, event completeness and current account entitlement unknown. Do not assume coverage equals bar history. |
| OHLCV/VWAP consistency | Local normalization preserves values. A split sample supports coherent price/VWAP division and inverse volume scaling, with provider rounding. Does not certify all adjustments/events. [R/A] | NVDA high anomaly remains in raw and adjusted source bars. |
| Coverage/feed | Docs advertise equities since 2016. SIP consolidates exchanges; IEX is one venue, materially different for volume factors. Historical SIP with end older than 15 minutes is documented without the live-SIP subscription. [D: A4,A5] | Old SIP access confirmed; no inference about recent SIP, OTC, corporate actions or subscription tier. |
| Cost/rate | Basic $0, 200 historical calls/min; Algo Trader Plus $99/month, 10,000/min and real-time consolidated coverage. Broker plans are different. [D: A4] | No subscription lookup or purchase; published ceilings are not measured throughput. |
| License | Personal/noncommercial terms and redistribution restrictions apply; public market-data redistribution requires permission. No blanket permission established for third-party LLM uploads, model training, institutional use or public derived outputs. [D/U: A6,A7] | Confirm applicable signed agreement and permitted aggregate results before publication. |

**Bounded NVDA check [A]:** two successful GETs to `https://data.alpaca.markets/v2/stocks/NVDA/bars`, each with `timeframe=1Day`, `start=2024-06-07`, `end=2024-06-11T23:59:59Z`, `feed=sip`, `asof=2024-06-11`, `limit=10`; first `adjustment=raw`, second `adjustment=split`. Both HTTP 200, three bars each, no next page. A preceding sandbox connection failed before any HTTP response; there was no provider/SDK retry, bulk retrieval, other authenticated endpoint, or paid-model request.

On June 10 both responses have high **195.95**, close **121.79**, VWAP **121.141317**, identical to the frozen row. June 7 raw close/VWAP are 1208.88/1200.53606 versus split 120.89/120.05; volume scales from 41,238,580 to 412,385,800. **The suspicious high originates in the source bar, not local normalization or split conversion.** Which underlying trade/condition or aggregation rule caused it remains unresolved. Bounds validation passes it, revealing a validation gap. No corrected high is asserted; no value was overwritten. `alpha003` does not use high, but other factors can. [A/R/I]

**Download feasibility [I]:** for roughly ten years/2,520 sessions, 300/1,000/3,000 constant securities mean 0.756m/2.52m/7.56m rows, or ideal lower bounds of 76/252/756 full 10k pages. Six float64 fields alone occupy about 36/121/363 MB (decimal), excluding index, JSON and intermediates. Actual paging, historical entrants/exits, symbol batching and validation add cost. A 60-day dense rolling temporary at 3,000 stocks can reach approximately 3.6 GB. Start with small symbol batches and measure peak memory; neither a new database nor the $99 plan is justified by daily-bar row counts alone.

## 4. Provider comparison

| Dimension | A: Alpaca, optionally external metadata | B: Massive (formerly Polygon), or combined | C: CRSP/WRDS |
|---|---|---|---|
| Historical coverage | Advertised since 2016. [A4] | Listed-stock archive from 2003-09-10; OTC from 2021-12-31; endpoint/plan depth varies. [M1] | Long daily/monthly history from 1925/26, exchange-dependent; active and inactive securities. [C1,C2] |
| Universe/identifiers | No demonstrated historical membership service; UUID/ticker mapping insufficient alone. | Dated ticker list, active/inactive, FIGI and CIK fields. Effective-dated records are revised, not archived information vintages; older fields may be blank and identifiers have continuity limits. CIK is issuer-level, not a unique share class. [M2,M3] | Permanent PERMNO security identity and historical names/status/distributions support reconstruction. Still verify eligibility dates and the licensed vintage; not every field is an as-known-then observation. [C1,C2] |
| Delisted/events/returns | Old-price/event coverage unverified; no documented delisting-return series found. | Delisted reference history and historical bars; experimental ticker events currently support only `ticker_change`, despite broader FAQ language. No CRSP-equivalent delisting-payoff series established. [M2–M4] | Explicit delisting information and total returns; missing delisting values still exist. CIZ daily returns incorporate delisting effects: do not mechanically add legacy DLRET again. [C2,C3] |
| OHLCV/VWAP | Direct fit to existing adapter; split-only pilot. | OHLCV plus optional VWAP; aggregates adjusted for splits, not dividends. Dividend metadata/factors are separate. Cross-provider sessions, rounding and identities require reconciliation. [M5,M6] | Price, volume and return definitions need mapping; some prices can represent quotes. Standard stock documentation does not establish the required full VWAP panel; never fabricate VWAP or treat quote high/low as trade extremes. Supplement bars only if licensed and identity-matched. [C2] |
| Published cost/access | $0 historical prototype may suffice; $99/month optional. External metadata adds its own license/cost. | Basic $0: 5 calls/min, two years; Starter $29/month: five-year bars; Developer $79: ten years; Advanced $199: full history; paid plans advertise unlimited calls. Reference history differs from bar history. Individual/nonprofessional pricing is not an institutional quote. [M2,M5,M7] | Institutional subscription and dataset entitlement required; no public fixed personal price verified. Existing university access may avoid incremental researcher charges, but WRDS login alone proves nothing. [C1] |
| Integration consequence | Least code change; external historical universe still needs event/terminal-payoff validation. | Metadata-only supplementation minimizes initial change; full Massive bars later could remove cross-provider joins. | Strongest basis for Route B, but not a drop-in six-field replacement; separate authoritative return labels are needed. |

**Licensing/LLM boundary [D/U]:** Massive individual terms exclude organizational use. Its data terms restrict sharing and model training/fine-tuning/distillation; tools acting solely on the user's behalf remain subject to source terms. On downgrade/termination, rights to out-of-plan history end and deletion is required within 30 days: do not budget a one-month download as perpetual data access. Public result publication and automated factor optimization rights need confirmation. [M8,M9]

WRDS prohibits loading retrieved data into generative AI except applicable vendor-specific protected-use permissions. The public page and indexed snippets differed on the exception list during this audit; no CRSP exception is assumed. **No WRDS/CRSP data was retrieved, opened or supplied to an assistant.** Only public documentation was consulted. Any later CRSP workflow must keep licensed rows outside assistant context and obtain explicit guidance about sharing even aggregated diagnostics. [C4]

## 5. Research-readiness gap matrix

Statuses describe the current implementation: READY = demonstrated within scope; PARTIAL = some support; MISSING = absent; UNKNOWN = unverified. P0 precedes meaningful research (Route A must explicitly bound any unresolved bias); P1 strengthens empirical validity; P2 can wait.

| Requirement | Status | Priority | Type / evidence and necessary action |
|---|---|---|---|
| 1. Historical survivorship-aware universe | MISSING | P0 | Data: hand-picked survivors. Reconstruct dated membership for population claims; Route A must retain a survivor-conditioned scope. |
| 2. Stable identity/ticker history | MISSING | P0 | Data: ticker-only joins can merge unrelated issuers or split one history. Use dated mapping; quarantine ambiguous matches. |
| 3. Corporate-action-consistent prices/returns | PARTIAL | P0 | Data + labels: split sample verified; dividends, terminal payoffs and anomaly policy missing. Declare price-return versus total-return estimand. |
| 4. Reliable cross-sectional evaluation | PARTIAL | P0 | Evaluator: corrected Rank IC works on complete pilot; sparse-calendar alignment/warm-up untested. Report coverage and overlap-aware uncertainty, not naive independent-day significance. |
| 5. Enough stocks/distinct factor values | PARTIAL | P0 | Data + evaluator: ten stocks yield ~2/group; parent quantile portfolios fail. Audit occupied groups, ties and usable dates on larger universe without forcing arbitrary tie breaks. |
| 6. Point-in-time eligibility/bias controls | MISSING | P0 | Data/design: use lagged liquidity/price and historical listing status; never select on future data completeness or future survivors. |
| 7. Search/selection/frozen final OOS | PARTIAL | P0 | Protocol: separate windows exist; selection feeds adaptive decisions and 2023–2025 has already been examined. Freeze a genuinely untouched holdout and budget before more research rounds. |
| 8. Signal availability/executable timing | PARTIAL | P0 | Evaluator: full day volume/VWAP arrives after bar completion; same-close label is statistical only. Define next-session entry and genuine holding-period cashflows before portfolio claims. |
| 9. Benchmark/cost/risk controls | PARTIAL | P1 | Evaluator/data: 10 bps proxy and endogenous benchmark exist; external aligned total-return benchmark, liquidity sensitivity, sector/size/beta checks absent. Executable accounting is already P0 under #8. |
| 10. Reproducibility/lineage/scaling | PARTIAL | P1 | Storage: frozen checksum/Git/run archives READY at pilot scale; pin request/asof, universe/labels and licensed vintage, benchmark RAM/time. Large distributed storage is P2, unnecessary now. |

Provider/account entitlements, comprehensive corporate-action coverage and publication/LLM permissions are **UNKNOWN/P0 verification items**, not confirmed missing vendor capabilities.

## 6. Recommended approach and trade-offs

**Route A — bounded low-cost prototype [I].** Start with ~300 US exchange-listed common equities, exclude ETFs/ADRs/preferreds/warrants/OTC by a documented classification. Prefer monthly dated eligibility and prior-60-session liquidity ranking, applied from the next session. Use accessible Alpaca SIP bars; Massive Starter reference history is a plausible $29/month supplement (subject to license), while Alpaca supplies older prices. If only today's list is available, freeze it before evaluating and label the entire experiment survivor-conditioned; it cannot support broad historical alpha claims. Do not silently discard failed former listings or select only complete panels. Can support evaluator hardening and restricted factor comparisons, not unbiased delisting-sensitive performance estimates.

Suggested initial research history: **2018–2025**, with 2016–2017 only as needed for warm-up/eligibility. Predefine search 2018–2020 and adaptive selection 2021–2025. These are proposals, not changes to the pilot. The already-inspected 2023–2025 period is not fresh OOS. Reserve 2026 only if project-wide non-use is verified and access is frozen until the full year and labels are available; otherwise use prospective 2027. Five-year Massive Starter bars cannot cover 2018 at today's date; Developer bars or Alpaca are needed. [I; plan evidence M5]

**Route B — historical research universe [I].** Confirm institutional CRSP rights first. Use dated common-stock classifications, permanent IDs, entries/exits and authoritative total returns; begin with the top 1,000 by lagged dollar liquidity and retain exiting constituents through the applicable payoff, then consider ~3,000. Add licensed, identity-matched Alpaca/Massive OHLCV/VWAP only for factors that require them. Unmatched former securities remain a measured coverage problem, never silent deletion. Without CRSP, Massive dated reference+bars is the strongest practical retail alternative, conditional on demonstrated delisted coverage, action handling and identity reconciliation; describe residual biases rather than branding it CRSP-equivalent.

**Reuse the panel contract.** `(datetime, instrument)` can hold stable string security IDs instead of tickers; six bar fields can remain unchanged. A small dated mapping/eligibility file and separate return-label/event file are justified because these facts cannot be represented by OHLCV alone. No database/service/security-master framework is required. Keep feature prices and authoritative total returns distinct: the current loader overwrites `returns` from close, so that path must not silently replace CRSP returns. Postpone intraday data, broad fundamentals, sophisticated risk models and distributed infrastructure. [R/I]

## 7. Minimal Phase 3B implementation plan

1. **Decide source rights and research scope:** institutional CRSP access check by the researcher; otherwise approve Route A's documented limits and any ongoing metadata subscription. Freeze eligibility, label semantics and untouched OOS before inspecting new results.
2. **Validate small lifecycle fixtures first:** ordinary split/dividend, rename, ticker reuse, suspension and delisting; compare source values and adjustment factors, investigate NVDA-like outliers, pin mapping dates. Block unresolved identity/payoff cases from broad claims, not silently from counts.
3. **Make targeted evaluator corrections:** session-grid labels with explicit missing/trading-status handling; past-only warm-up; no cross-stage label leakage; next-session signal timing; valid non-overlapping holdings or daily marked-to-market accounting instead of compounding overlapping labels. Validate benchmark horizon and cost conventions. Preserve pilot outputs as historical diagnostics; do not loosen research gates.
4. **Then acquire ~300 names in bounded batches** using the existing adapter, one canonical Parquet and compact metadata/eligibility/label files. Record every failed symbol, request settings, retrieval timestamp and checksum. Measure calendar coverage, factor uniqueness, quantile success and peak memory before growing.
5. **Offline acceptance before another LLM call:** fixed parent/candidate evaluation on both windows, usable groups/coverage reported, identity/return cases reconciled and final OOS sealed. If any P0 remains, continue engineering only. No change to search, memory or promotion is needed for this audit's recommendation.

## 8. Unresolved questions and verification requirements

- Obtain Alpaca confirmation of historical inactive-asset completeness, identity behavior across mergers/reused tickers, corporate-action coverage start and terminal-payoff availability. Two successful NVDA requests prove none of these entitlements.
- Ask Alpaca about the June 10 high and adjustment rounding; a bounded trade-condition/session investigation or independently licensed reference is needed to identify the underlying error. Do not invent a replacement or assume the regular-session high equals the vendor daily high.
- Confirm Massive dated-list completeness (especially blank historical types), former-ticker bar retrieval, dividend/spin-off/merger payoff handling, VWAP adjustment and subscription retention rights. No Massive API was called.
- Confirm the actual CRSP dataset/vintage/license and OHLC/VWAP field availability; reconcile CIZ versus legacy return conventions in an approved environment. No CRSP entitlement was tested.
- Check each provider's institutional, publication, third-party AI and factor-optimization permissions. Access to a documented endpoint or AI integration does not grant rights to all uses.
- Larger-universe quantile reliability, RAM/runtime and outlier prevalence are unmeasured; estimates above are sizing arithmetic, not benchmark results.

## 9. Official source links and verification dates

All links checked **2026-11-23**. Prices are published USD monthly individual-plan figures, not account quotes; current contracts and entitlements control. Source IDs above refer to these references.

- **A1:** [Alpaca Assets](https://docs.alpaca.markets/us/reference/get-v2-assets-1).
- **A2:** [Historical bars: adjustment, asof, feed and pagination](https://docs.alpaca.markets/us/reference/stockbarsingle-1).
- **A3:** [Corporate actions: types, process dates, availability caveat](https://docs.alpaca.markets/us/reference/corporateactions-1).
- **A4:** [Market-data coverage, plans and rate limits](https://docs.alpaca.markets/us/v1.1/docs/about-market-data-api).
- **A5:** [Market Data FAQ: delayed SIP access and feed differences](https://docs.alpaca.markets/us/docs/market-data-faq).
- **A6:** [Alpaca Terms and Conditions](https://s3.amazonaws.com/files.alpaca.markets/disclosures/library/TermsAndConditions.pdf).
- **A7:** [Customer Agreement: market-data use](https://files.alpaca.markets/disclosures/library/AcctAppMarginAndCustAgmt.pdf).
- **M1:** [Massive historical coverage and rolling entitlements](https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-massive-have).
- **M2:** [All Tickers: historical date, active flag, identifiers, reference-plan history](https://massive.com/docs/rest/stocks/tickers/all-tickers).
- **M3:** [Historical reference reconstruction and revision limitations](https://massive.com/knowledge-base/article/does-massive-have-a-downloadable-security-master).
- **M4:** [Ticker Events: experimental, ticker-change-only schema](https://massive.com/docs/rest/stocks/corporate-actions/ticker-events).
- **M5:** [Custom bars: OHLCV/VWAP, adjustments and plan history](https://massive.com/docs/rest/stocks/aggregates/custom-bars).
- **M6:** [Dividend amounts and historical adjustment factors](https://massive.com/knowledge-base/article/does-massive-adjust-historic-dividends-for-splits).
- **M7:** [Stock pricing](https://massive.com/pricing?product=stocks).
- **M8:** [Individual terms](https://massive.com/legal/individuals-terms-of-service).
- **M9:** [Market-data terms §§1, 5, 8: AI, sharing and retention](https://massive.com/legal/market-data-terms-of-service).
- **C1:** [CRSP product and subscription information, now Morningstar](https://indexes.morningstar.com/research-data-products/crsp-us-stock-databases).
- **C2:** [Public CRSP stock/index data definitions: identities, prices, distributions and delisting returns](https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/).
- **C3:** [WRDS public CIZ event-study methodology: delisting incorporated](https://wrds-www.wharton.upenn.edu/pages/wrds-research/macros/run-an-event-study-ciz-format-macro/).
- **C4:** [WRDS AI policy](https://wrds-www.wharton.upenn.edu/pages/about/ai-policy-on-chatgpt-and-other-generative-ai-tools/).

Only this report was added. No code/configuration/test changes, bulk download, trading, factor-generation request or Phase 3B implementation was performed.
