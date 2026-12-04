# AlphaRefinery

> A stateful, LLM-driven framework for iterative quantitative alpha research and factor refinement.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[中文说明](./README_CN.md)

<p align="center">
  <img src="./docs/assets/alpharefinery_cover.png" alt="AlphaRefinery cover" width="92%">
</p>

## Overview

AlphaRefinery organizes formulaic alpha development as a continuing research process rather than a sequence of isolated prompts. It combines curated factor families, LLM-generated expressions, deterministic validation, empirical evaluation, stateful search, lineage, and research memory.

The framework was originally developed for daily A-share factor research. The legacy research architecture remains implemented, while recent work has connected the same core loop to a U.S. equity environment based on Alpaca daily data. The U.S. work is a validated engineering and research prototype; it is not yet evidence of a systematically validated multi-round discovery system.

AlphaRefinery currently helps researchers ask a bounded question:

> Given an economically motivated factor family and its accumulated evidence, which constrained refinement should be evaluated next?

Economic meaning enters mainly through human-curated family definitions, seed expressions, objectives, candidate roles, and prompt constraints. The system does not yet independently establish economic mechanisms, guarantee semantic fidelity, or validate a financial hypothesis without researcher review.

## Research motivation and core ideas

### Economically guided factor refinement

A factor family records an interpretation, canonical seed, known weaknesses, refinement axes, and hard constraints. These definitions guide the LLM toward nearby, interpretable candidates while the expression validator enforces the available fields and operator grammar.

This design makes economic guidance explicit and inspectable. It should be understood as structured researcher input, not autonomous economic reasoning.

### Stateful multi-round search

Each evaluated candidate becomes part of a search history with its parent, lineage, metrics, status, and artifacts. Search state carries forward the current frontier and continuation context, allowing later rounds to build on earlier results instead of restarting from a blank prompt.

The implemented scheduler supports broad exploration, focused refinement, confirmation, and transfer-oriented stages. U.S. multi-round behavior remains a research target rather than a validated result.

### Diversity-aware exploration

Frontier scoring balances candidate quality with expandability and similarity. Maximum Marginal Relevance (MMR) reranking and dual-parent continuation can preserve an alternative branch when immediate top-one selection would collapse the search too early.

These mechanisms support exploration; they do not prove that retained branches are economically distinct or predictively durable.

### Structured research memory

Research memory summarizes prior candidates, outcomes, lineage, failure patterns, and reusable motifs. Prompt construction and continuation logic can retrieve this context so later rounds can reuse evidence without exposing raw market observations to the model.

The memory layer records research experience. Its usefulness for long-horizon autonomous discovery has not yet been established empirically.

### Evaluation-driven feedback

Candidate evaluation combines predictive Rank IC and ICIR with stability, redundancy, grouping, turnover, and portfolio diagnostics where those metrics are valid. Candidate-versus-parent comparisons and research keep/drop decisions feed the archive and search state.

Predictive labels and portfolio diagnostics have separate semantics. Incomplete portfolio results are labeled as partial diagnostics and are excluded from formal research feedback.

## Architecture and research workflow

```mermaid
flowchart LR
    A[Seed Families] --> B[Research Policy<br/>and Parent Selection]
    B --> C[LLM Factor<br/>Generation]
    C --> D[Validation<br/>and Evaluation]
    D --> E[Candidate<br/>Selection]
    E --> F[Research Memory<br/>and Search State]
    F --> B
    G[(Factor Registry)] -. expressions and operators .-> C
    G -. factor computation .-> D
    H[(Data Infrastructure)] -. validated panels .-> D
```

The methodological loop lives in [`factors_store/llm_refine/`](./factors_store/llm_refine/). The factor registry and data adapters provide computation and data contracts; archives and reports preserve the evidence produced by each run.

## Current implementation and research status

### Implemented research architecture

- Family definitions with seeds, objectives, roles, and constraints.
- Prompt construction, provider adapters, JSON parsing, expression normalization, and field-aware validation.
- Factor computation through the existing registry and operator set.
- Search and selection evaluation, candidate-parent comparison, redundancy diagnostics, and keep/drop decisions.
- Frontier scoring, MMR reranking, branch lineage, dual-parent continuation, search-state persistence, and layered memory snapshots.
- Isolated archives, run artifacts, reports, and optional promotion workflows.

The original A-share architecture and legacy prompt path remain available for compatibility. Historical datasets and private server state are not distributed with this repository, so the original experiments cannot be reproduced from a clean checkout alone.

### Validated U.S. research prototype

The latest verified U.S. infrastructure baseline is commit `2e03e30`.

| Area | Verified status |
|---|---|
| Market data | Alpaca SIP daily equity bars with provider-supplied split adjustment |
| Universe | Frozen 300-stock current-survivor manifest; 292 securities have observed bars |
| Historical span | 2018-01-01 through 2025-12-31 |
| Data contract | `MultiIndex(datetime, instrument)` with `open`, `high`, `low`, `close`, `volume`, and nullable `vwap` |
| Predictive evaluation | Exchange-session-aligned five-session forward returns, stage-bounded labels, and past-only factor warm-up |
| Live LLM path | One genuine single-round generation, validation, evaluation, decision, state-update, and archive cycle verified |
| Portfolio diagnostics | Next-session execution convention with simplified research-level mark-to-market valuation |
| Offline verification | 41 tests passed in the latest recorded verification |

The 300-stock universe is selected from a current asset snapshot and is therefore survivor-conditioned, not point-in-time. Current tickers do not provide a complete historical security master, and known identity boundaries are quarantined only where supported by evidence.

Portfolio metrics are simplified mark-to-market estimates for factor research. They are marked `is_executable=false` and do not constitute executable or total-return performance. The evaluator does not model dividends, delisting payoffs, spreads, borrow, market impact, or guaranteed liquidation.

The U.S. selection period has already been used adaptively. No independent final out-of-sample period has been configured or evaluated. U.S. multi-round LLM research has not yet been systematically tested.

See the evidence and exact limitations in:

- [U.S. 300-stock pilot](./docs/us_universe_300_pilot.md)
- [U.S. research evaluation semantics](./docs/us_research_evaluation.md)
- [Portfolio mark-to-market follow-up](./docs/us_portfolio_mark_to_market.md)
- [Live single-round LLM verification](./docs/us_llm_round_2e.md)

## Quick start

### Install and run offline checks

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[us-data]"
python -m pip install pytest
PYTHONPATH=. MPLCONFIGDIR=/tmp/alpharefinery-mpl python -m pytest -q
```

The test suite uses synthetic or mocked inputs and does not require market-data or LLM credentials.

### Build the small U.S. data pilot

Create an ignored `api_keys.env` at the repository root:

```dotenv
ALPACA_API_KEY=your_key
ALPACA_SECRET_KEY=your_secret
```

Then download and evaluate the ten-stock engineering panel:

```bash
python scripts/us_data_pilot.py download --feed sip --adjustment split
python scripts/us_data_pilot.py evaluate
```

This step makes external Alpaca requests and depends on account entitlements. SIP is never silently replaced by IEX. Market data and credentials remain outside Git. See [U.S. data setup](./docs/us_data.md).

### Run the frozen offline research path

If the ignored `reliability_v2` panel is already available locally, the fixed-candidate path runs without an LLM call:

```bash
python scripts/us_research_pilot.py --config config/us_research_reliability.yaml
```

Live refinement additionally requires an OpenAI-compatible provider, an isolated archive and run directory, and an explicit review of the prompt and evaluation protocol. Start with the [`run_refine_loop` documentation](./factors_store/llm_refine/README.md) and the [recorded U.S. live-round protocol](./docs/us_llm_round_2e.md). Never commit provider credentials or raw market data.

## Current research directions

The following topics are exploratory directions, not implemented claims:

- **Deeper economic grounding.** Represent financial mechanisms and falsifiable assumptions beyond prompt-level family guidance.
- **Research decisions versus factor realization.** Separate high-level hypothesis or schema selection from the stochastic translation of that plan into an executable expression.
- **Uncertainty-aware realization.** Measure variation across repeated LLM realizations and carry uncertainty into candidate comparison.
- **Experience-adaptive search.** Learn when to explore, refine, transfer, or stop from accumulated research outcomes without obscuring researcher control.
- **Library-aware discovery.** Search for complementary predictive information relative to an existing factor library, with stronger semantic and statistical redundancy checks.

The separation between semantic research plans and factor implementation is also explored by **AlphaSchema**. AlphaRefinery does not currently implement an AlphaSchema-style semantic-space surrogate model; the related work helps frame a useful future distinction between research intent and expression realization.

## Documentation and limitations

- [`llm_refine` subsystem guide](./factors_store/llm_refine/README.md)
- [U.S. data capability audit](./docs/us_data_capability_audit.md)
- [Temporal-integrity semantics](./docs/us_temporal_integrity.md)
- [Data and evaluation reliability audit](./docs/us_research_reliability.md)
- [Artifact conventions](./artifacts/README.md)

AlphaRefinery is research software under active development. A valid expression, favorable in-sample metric, or recorded research keep is not evidence of economic causality, robustness, implementability, or future returns. Reproducible research requires frozen inputs, precommitted evaluation windows, complete provenance, and a genuinely untouched final sample.

## References

- Zura Kakushadze, [*101 Formulaic Alphas*](https://arxiv.org/abs/1601.00991), 2016.
- Haochen Luo et al., [*EvoAlpha: Evolutionary Alpha Factor Discovery with Large Language Models*](https://openreview.net/forum?id=ALpLmURYWy), 2025.
- Jingyang Yi et al., [*AlphaSchema: Exploring the Space of Trading Semantics for LLM-Based Alpha Mining*](https://arxiv.org/abs/2607.26642), 2026.

## License

AlphaRefinery is released under the [MIT License](./LICENSE).
