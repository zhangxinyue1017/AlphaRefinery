# AlphaRefinery

> 一个面向迭代式量化 Alpha 研究与因子精炼的、有状态的 LLM 驱动框架。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[English](./README.md)

<p align="center">
  <img src="./docs/assets/alpharefinery_cover.png" alt="AlphaRefinery cover" width="92%">
</p>

## 项目概览

AlphaRefinery 将公式化 Alpha 开发组织为持续的研究过程，而不是彼此割裂的多次提示。框架结合了人工整理的因子家族、LLM 生成的表达式、确定性校验、实证评估、有状态搜索、谱系以及研究记忆。

框架最初面向 A 股日频因子研究开发。原有研究架构仍然保留，近期工作则将同一核心循环接入了基于 Alpaca 日频数据的美国股票研究环境。美国侧目前是经过验证的工程与研究原型，尚不能作为系统化多轮发现能力已经得到验证的证据。

AlphaRefinery 当前协助研究者回答一个有明确边界的问题：

> 给定一个具有经济动机的因子家族及其累积证据，下一步应评估哪一种受约束的精炼方案？

经济含义目前主要来自人工整理的家族定义、种子表达式、目标、候选角色和提示约束。系统尚不能独立建立经济机制、保证语义一致性，或在没有研究者审查的情况下验证金融假设。

## 研究动机与核心思路

### 经济引导的因子精炼

每个因子家族记录经济解释、标准种子、已知弱点、精炼方向和硬约束。这些定义引导 LLM 生成邻近且可解释的候选，同时表达式校验器约束可用字段和运算符语法。

这种设计让经济引导变得显式且可检查。它应被理解为结构化的研究者输入，而不是自主经济推理。

### 有状态的多轮搜索

每个完成评估的候选都会进入搜索历史，并记录父节点、谱系、指标、状态和产物。搜索状态持续保留当前 frontier 和后续研究上下文，使后续轮次能够基于既有结果继续，而不是从空白提示重新开始。

现有 scheduler 支持 broad exploration、focused refinement、confirmation 和 transfer-oriented 等阶段。美国侧的多轮行为仍是待研究目标，而不是已验证结论。

### 考虑多样性的探索

Frontier scoring 同时考虑候选质量、可扩展性和相似度。Maximum Marginal Relevance（MMR）重排与双父节点延续机制可以保留替代分支，避免搜索过早收缩到即时 top-one。

这些机制服务于探索，但并不能证明保留的分支在经济上独立，或具有持久预测能力。

### 结构化研究记忆

研究记忆汇总历史候选、结果、谱系、失败模式和可复用 motif。提示构建与延续逻辑可以检索这些上下文，使后续轮次利用已有证据，同时不向模型发送原始市场观测。

记忆层记录的是研究经验；其对长期自主发现的实际价值尚未得到系统验证。

### 评估驱动的反馈

候选评估以预测性 Rank IC 和 ICIR 为核心，并在指标有效时结合稳定性、冗余度、分组、换手率和组合诊断。候选与父因子的比较以及 research keep/drop 决策会写入 archive 和搜索状态。

预测标签与组合诊断具有不同语义。不完整的组合结果会被明确标记为 partial diagnostics，并从正式研究反馈中排除。

## 架构与研究流程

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

方法层循环位于 [`factors_store/llm_refine/`](./factors_store/llm_refine/)。因子 registry 和数据适配器提供计算能力与数据契约；archive 与报告保存每次运行产生的研究证据。

## 当前实现与研究状态

### 已实现的研究架构

- 带有种子、目标、角色和约束的因子家族定义。
- 提示构建、provider 适配、JSON 解析、表达式标准化和字段感知校验。
- 通过现有 registry 与运算符集合完成因子计算。
- 搜索期和选择期评估、候选与父因子比较、冗余诊断和 keep/drop 决策。
- Frontier scoring、MMR 重排、分支谱系、双父节点延续、搜索状态持久化和分层记忆快照。
- 隔离的 archive、运行产物、报告以及可选 promotion 流程。

原有 A 股架构和 legacy prompt 路径继续保留，以维持兼容性。历史数据集与原服务器私有状态不随仓库分发，因此仅凭干净 checkout 无法重现原始实验。

### 已验证的美国股票研究原型

最近一次完成验证的美国基础设施基线为 commit `2e03e30`。

| 范围 | 已验证状态 |
|---|---|
| 市场数据 | Alpaca SIP 日频股票 bars，使用 provider 提供的 split adjustment |
| 股票范围 | 冻结的 300 只当前存续股票清单；其中 292 只有实际 bars |
| 历史区间 | 2018-01-01 至 2025-12-31 |
| 数据契约 | `MultiIndex(datetime, instrument)`，字段为 `open`、`high`、`low`、`close`、`volume` 和可空 `vwap` |
| 预测评估 | 与交易所 session 对齐的五个 session 远期收益、限制在阶段内部的标签、只使用过去数据的因子 warm-up |
| 真实 LLM 路径 | 已验证一次真实的单轮生成、校验、评估、决策、状态更新和归档流程 |
| 组合诊断 | 下一 session 执行约定与简化的研究级 mark-to-market 估值 |
| 离线验证 | 最近一次记录中共有 41 项测试通过 |

300 只股票来自当前资产快照，因此具有 survivor conditioning，并非 point-in-time 股票池。当前 ticker 无法构成完整的历史 security master；只有在证据支持时，已知身份边界才会被隔离。

组合指标是服务于因子研究的简化 mark-to-market 估计，并标记为 `is_executable=false`。这些指标不代表可执行或 total-return 表现。评估器没有模拟股息、退市回报、点差、借券、市场冲击或保证清算。

美国选择期已经被自适应使用。项目尚未配置或评估独立的最终样本外区间，也尚未系统测试美国侧多轮 LLM 研究。

详细证据与限制见：

- [美国 300 股票 pilot](./docs/us_universe_300_pilot.md)
- [美国研究评估语义](./docs/us_research_evaluation.md)
- [组合 mark-to-market follow-up](./docs/us_portfolio_mark_to_market.md)
- [真实单轮 LLM 验证](./docs/us_llm_round_2e.md)

## 快速开始

### 安装并运行离线检查

项目要求 Python 3.10 或更高版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[us-data]"
python -m pip install pytest
PYTHONPATH=. MPLCONFIGDIR=/tmp/alpharefinery-mpl python -m pytest -q
```

测试使用合成或 mock 输入，不需要市场数据或 LLM 凭据。

### 构建小型美国数据 pilot

在仓库根目录创建被 Git 忽略的 `api_keys.env`：

```dotenv
ALPACA_API_KEY=your_key
ALPACA_SECRET_KEY=your_secret
```

然后下载并评估十只股票的工程测试面板：

```bash
python scripts/us_data_pilot.py download --feed sip --adjustment split
python scripts/us_data_pilot.py evaluate
```

该步骤会向 Alpaca 发出外部请求，并依赖账户权限。SIP 不会被静默替换为 IEX。市场数据和凭据均保留在 Git 之外。详见[美国数据设置](./docs/us_data.md)。

### 运行冻结的离线研究路径

如果本地已经存在被忽略的 `reliability_v2` panel，可以在不调用 LLM 的情况下运行固定候选路径：

```bash
python scripts/us_research_pilot.py --config config/us_research_reliability.yaml
```

真实 refinement 还需要 OpenAI-compatible provider、隔离的 archive 与 run 目录，并在调用前明确审查 prompt 和评估协议。请先阅读 [`run_refine_loop` 文档](./factors_store/llm_refine/README.md)和[已记录的美国真实单轮协议](./docs/us_llm_round_2e.md)。不要提交 provider 凭据或原始市场数据。

## 当前研究方向

以下内容是探索方向，不代表已经实现的能力：

- **更深入的经济基础。** 在 prompt-level family guidance 之外表达金融机制和可证伪假设。
- **研究决策与因子实现分离。** 将高层假设或 schema 的选择，与把计划随机实现为可执行表达式的过程分开。
- **不确定性感知的实现。** 衡量多次 LLM realization 之间的差异，并将不确定性纳入候选比较。
- **由经验自适应的搜索。** 从累积研究结果中学习何时探索、精炼、迁移或停止，同时保留研究者控制。
- **考虑现有因子库的发现。** 相对已有因子库搜索互补预测信息，并采用更强的语义与统计冗余检查。

**AlphaSchema** 也研究了语义研究计划与因子实现之间的分离。AlphaRefinery 当前并未实现 AlphaSchema 风格的语义空间 surrogate model；相关工作帮助界定了未来区分研究意图与表达式实现的方向。

## 文档与限制

- [`llm_refine` 子系统说明](./factors_store/llm_refine/README.md)
- [美国数据能力审计](./docs/us_data_capability_audit.md)
- [时间完整性语义](./docs/us_temporal_integrity.md)
- [数据与评估可靠性审计](./docs/us_research_reliability.md)
- [研究产物约定](./artifacts/README.md)

AlphaRefinery 是持续开发中的研究软件。一个有效表达式、较好的样本内指标或已记录的 research keep，都不能证明经济因果、稳健性、可执行性或未来收益。可复现研究需要冻结输入、预先确定评估区间、完整的 provenance，以及真正未被使用过的最终样本。

## 参考文献

- Zura Kakushadze，[《101 Formulaic Alphas》](https://arxiv.org/abs/1601.00991)，2016。
- Haochen Luo 等，[《EvoAlpha: Evolutionary Alpha Factor Discovery with Large Language Models》](https://openreview.net/forum?id=ALpLmURYWy)，2025。
- Jingyang Yi 等，[《AlphaSchema: Exploring the Space of Trading Semantics for LLM-Based Alpha Mining》](https://arxiv.org/abs/2607.26642)，2026。

## 许可证

AlphaRefinery 使用 [MIT License](./LICENSE)。
