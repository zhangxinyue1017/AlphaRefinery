from __future__ import annotations

import unittest
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from factors_store._vendor.gpqlib_runtime.evaluation.single_factor_eval.single_factor_backtest import (
    BacktestConfig,
    compute_next_open_backtest,
    run_single_factor_backtest,
    summarize_group_backtest,
    summarize_quantile_coverage,
)
from factors_store._vendor.gpqlib_runtime.evaluation.single_factor_eval.report import build_summary_row
from factors_store.llm_refine.evaluation.decisions import _candidate_decision, _ensure_keep_floor
from factors_store.llm_refine.core.archive import insert_evaluations
from factors_store.llm_refine.core.seed_loader import load_seed_pool
from factors_store.llm_refine.memory.builder import _metric_snapshot
from factors_store.llm_refine.prompting.prompt_builder import _format_metric_line


def _fixture() -> tuple[pd.Series, pd.DataFrame, pd.Series, pd.DataFrame]:
    sessions = pd.bdate_range("2024-01-02", periods=6)
    instruments = tuple(f"S{i}" for i in range(1, 7))
    index = pd.MultiIndex.from_product(
        [sessions, instruments], names=["datetime", "instrument"]
    )
    factor = pd.Series(
        np.tile(np.arange(1.0, 7.0), len(sessions)),
        index=index,
        name="factor",
    )
    one_day_returns = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    open_wide = pd.DataFrame(100.0, index=sessions, columns=instruments)
    for pos in range(1, len(sessions)):
        open_wide.iloc[pos] = open_wide.iloc[pos - 1] * (1.0 + one_day_returns)
    open_price = open_wide.stack(future_stack=True).reindex(index)
    price_panel = pd.DataFrame(
        {
            "open": open_price,
            # Deliberately unrelated close values: execution must not use them.
            "close": np.linspace(10.0, 1000.0, len(index)),
        },
        index=index,
    )
    label = pd.Series(
        np.tile(np.arange(0.06, 0.0, -0.01), len(sessions)),
        index=index,
        name="label",
    )
    exposures = pd.DataFrame(index=index)
    return factor, price_panel, label, exposures


class ResearchEvaluationCorrectnessTests(unittest.TestCase):
    def test_zero_volume_prices_cannot_supply_entry_or_exit_fills(self) -> None:
        factor, prices, _, _ = _fixture()
        sessions = factor.index.get_level_values("datetime").unique()
        prices["volume"] = 100.
        prices.loc[(sessions[2], "S6"), "volume"] = 0.
        result = compute_next_open_backtest(factor, prices, n_groups=3, min_stocks=6)
        self.assertEqual(result[4].iloc[0]["portfolio_failure_reason"], "missing_selected_exit_open")
        self.assertEqual(result[4].iloc[1]["valid_stock_count"], 5)
        self.assertTrue(result[1]["long_short_net"].isna().all())
        self.assertTrue(prices["open"].notna().all())  # No source values mutated.

    def test_partial_metrics_cannot_enter_decisions_archive_prompt_or_memory(self) -> None:
        factor, prices, label, exposures = _fixture()
        sessions = factor.index.get_level_values("datetime").unique()
        prices.loc[(sessions[4], "S6"), "open"] = np.nan
        result = run_single_factor_backtest(
            factor=factor, price_panel=prices, label=label, exposures=exposures,
            config=BacktestConfig(n_groups=3, min_stocks=6, pure_mode="none", portfolio_mode="next_open_daily"),
        )
        row = build_summary_row(result)
        self.assertEqual(row["quantile_holding_window_dates"], 4)
        self.assertEqual(row["quantile_valid_portfolio_return_dates"], 2)
        self.assertEqual(row["quantile_first_valid_execution_date"], str(sessions[1].date()))
        self.assertEqual(row["quantile_last_valid_exit_date"], str(sessions[3].date()))
        self.assertFalse(row["portfolio_metrics_valid"])
        self.assertTrue(np.isfinite(row["partial_net_ann_return"]))
        self.assertNotIn("partial_net_ann_return", _metric_snapshot(row))
        self.assertTrue(np.isfinite(result["metrics"]["partial_portfolio_diagnostics"]["net_ann_return"]))
        self.assertTrue(np.isfinite(row["quick_rank_ic_mean"]))
        for key in ("net_ann_return", "net_sharpe", "mean_turnover", "net_excess_ann_return"):
            self.assertTrue(np.isnan(row[key]))
            self.assertTrue(np.isnan(_metric_snapshot(row)[key]))
        row.update(role="candidate", expression="fixed", candidate_id="fixture")
        decision, reason = _candidate_decision(pd.Series(row), pd.Series(row))
        self.assertEqual(decision, "research_drop")
        row.update(decision=decision, decision_reason=reason)
        # Even the broad-stage keep floor cannot rescue invalid evaluation input.
        kept = _ensure_keep_floor(pd.DataFrame([row]), stage_mode="new_family_broad")
        self.assertEqual(kept.iloc[0]["decision"], "research_drop")
        family = load_seed_pool("config/us_research_300_pilot.yaml").get_family("open_volume_correlation")
        feedback = _format_metric_line("fixture", row, family)
        self.assertIn("Sharpe=NA", feedback)
        self.assertIn("AnnReturn=NA", feedback)
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "archive.db"
            insert_evaluations(db_path=db, run_id="fixture", rows=[row])
            with sqlite3.connect(db) as conn:
                archived = conn.execute("SELECT net_sharpe, net_ann_return, mean_turnover, decision FROM evaluations").fetchone()
            self.assertEqual(archived, (None, None, None, "research_drop"))

    def test_complete_portfolio_metrics_remain_available(self) -> None:
        factor, prices, label, exposures = _fixture()
        result = run_single_factor_backtest(
            factor=factor, price_panel=prices, label=label, exposures=exposures,
            config=BacktestConfig(n_groups=3, min_stocks=6, pure_mode="none", portfolio_mode="next_open_daily"),
        )
        self.assertTrue(result["metrics"]["group_backtest"]["portfolio_metrics_valid"])
        self.assertTrue(np.isfinite(result["metrics"]["group_backtest"]["net_ann_return"]))
        self.assertNotIn("partial_portfolio_diagnostics", result["metrics"])

    def test_next_open_alignment_nonoverlap_and_cost(self) -> None:
        factor, price_panel, _label, _exposures = _fixture()
        result = compute_next_open_backtest(
            factor,
            price_panel,
            n_groups=3,
            min_stocks=6,
            cost_bps=10.0,
        )
        group_returns, long_short, long_only, _groups, coverage, _, _ = result
        sessions = factor.index.get_level_values("datetime").unique()

        self.assertEqual(long_short.index[0], sessions[1])
        self.assertEqual(long_short.iloc[0]["signal_date"], sessions[0])
        self.assertEqual(long_short.iloc[0]["exit_date"], sessions[2])
        self.assertAlmostEqual(group_returns.iloc[0]["G1"], 0.015)
        self.assertAlmostEqual(group_returns.iloc[0]["G3"], 0.055)
        self.assertAlmostEqual(long_short.iloc[0]["long_short_gross"], 0.04)
        self.assertAlmostEqual(long_short.iloc[0]["turnover"], 1.0)
        self.assertAlmostEqual(long_short.iloc[0]["cost"], 0.001)
        self.assertAlmostEqual(long_short.iloc[0]["long_short_net"], 0.039)
        self.assertAlmostEqual(long_only.iloc[0]["turnover"], 0.5)
        self.assertAlmostEqual(long_only.iloc[0]["cost"], 0.0005)
        self.assertGreater(long_short.iloc[1]["turnover"], 0.0)
        self.assertEqual(int(coverage.iloc[0]["G1_size"]), 2)
        self.assertEqual(int(coverage.iloc[0]["G2_size"]), 2)
        self.assertEqual(int(coverage.iloc[0]["G3_size"]), 2)

    def test_close_prices_do_not_affect_next_open_execution(self) -> None:
        factor, price_panel, _label, _exposures = _fixture()
        baseline = compute_next_open_backtest(
            factor, price_panel, n_groups=3, min_stocks=6
        )[1]
        changed = price_panel.copy()
        changed["close"] *= 1_000_000.0
        after = compute_next_open_backtest(
            factor, changed, n_groups=3, min_stocks=6
        )[1]
        pd.testing.assert_frame_equal(baseline, after)

    def test_missing_exit_price_invalidates_holding_period(self) -> None:
        factor, price_panel, _label, _exposures = _fixture()
        sessions = factor.index.get_level_values("datetime").unique()
        price_panel.loc[(sessions[2], "S6"), "open"] = np.nan
        result = compute_next_open_backtest(
            factor, price_panel, n_groups=3, min_stocks=6, cost_bps=10.0
        )
        long_short = result[1]
        coverage = result[4]

        self.assertTrue(np.isnan(long_short.iloc[0]["long_short_gross"]))
        self.assertTrue(np.isnan(long_short.iloc[0]["turnover"]))
        self.assertTrue(np.isnan(long_short.iloc[0]["cost"]))
        self.assertFalse(bool(coverage.iloc[0]["valid_portfolio_return"]))
        self.assertEqual(int(coverage.iloc[0]["valid_return_count"]), 5)
        self.assertEqual(
            coverage.iloc[0]["portfolio_failure_reason"], "missing_selected_exit_open"
        )
        self.assertFalse(bool(coverage.iloc[0]["portfolio_state_valid_after"]))
        self.assertEqual(
            coverage.iloc[1]["portfolio_failure_reason"], "portfolio_state_previously_invalid"
        )
        coverage_summary = summarize_quantile_coverage(coverage)
        self.assertTrue(coverage_summary["portfolio_state_invalidated"])
        self.assertEqual(
            coverage_summary["portfolio_state_invalidation_date"],
            str(sessions[0].date()),
        )
        self.assertEqual(
            coverage_summary["portfolio_state_invalidation_execution_date"],
            str(sessions[1].date()),
        )
        self.assertEqual(
            coverage_summary["portfolio_state_invalidation_exit_date"],
            str(sessions[2].date()),
        )
        self.assertEqual(coverage_summary["portfolio_state_invalidation_instruments"], "S6")
        self.assertEqual(coverage_summary["missing_price_failure_dates"], 1.0)

        missing_factor = factor.copy()
        missing_factor.loc[(sessions[0], "S3")] = np.nan
        missing_factor_coverage = compute_next_open_backtest(
            missing_factor, price_panel, n_groups=3, min_stocks=6
        )[4]
        self.assertEqual(int(missing_factor_coverage.iloc[0]["valid_stock_count"]), 5)
        self.assertFalse(bool(missing_factor_coverage.iloc[0]["valid_grouping"]))

    def test_ties_do_not_manufacture_quantile_groups(self) -> None:
        factor, price_panel, _label, _exposures = _fixture()
        sessions = factor.index.get_level_values("datetime").unique()
        factor.loc[:] = np.tile([1.0, 1.0, 2.0, 2.0, 2.0, 2.0], 6)
        result = compute_next_open_backtest(
            factor, price_panel, n_groups=3, min_stocks=6
        )
        coverage = result[4]
        summary = summarize_quantile_coverage(coverage)

        eligible = coverage[coverage["execution_date"].notna()]
        self.assertTrue((eligible["valid_stock_count"] == 6).all())
        self.assertTrue((eligible["distinct_factor_count"] == 2).all())
        self.assertTrue((eligible["formed_groups"] == 0).all())
        self.assertEqual(summary["valid_grouping_fraction"], 0.0)

        mixed_factor, _, _, _ = _fixture()
        mixed_factor.loc[sessions[1]] = [1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
        mixed = compute_next_open_backtest(
            mixed_factor, price_panel, n_groups=3, min_stocks=6, cost_bps=10.0
        )
        self.assertFalse(bool(mixed[4].iloc[1]["valid_grouping"]))
        self.assertEqual(mixed[1].iloc[1]["long_short_gross"], 0.0)
        self.assertGreater(mixed[1].iloc[1]["turnover"], 0.0)
        self.assertLess(mixed[1].iloc[1]["long_short_net"], 0.0)

    def test_external_benchmark_uses_same_open_to_open_dates(self) -> None:
        factor, price_panel, _label, _exposures = _fixture()
        sessions = factor.index.get_level_values("datetime").unique()
        benchmark = pd.Series(
            [100.0, 200.0, 202.0, 204.02, 206.0602, 208.120802],
            index=sessions,
        )
        price_panel["benchmark_open"] = benchmark.reindex(
            price_panel.index.get_level_values("datetime")
        ).to_numpy()
        result = compute_next_open_backtest(
            factor, price_panel, n_groups=3, min_stocks=6
        )
        benchmark_returns = result[6]
        metrics, _ = summarize_group_backtest(
            result[0], result[1], result[2], benchmark_returns=benchmark_returns
        )

        self.assertIsNotNone(benchmark_returns)
        assert benchmark_returns is not None
        self.assertEqual(benchmark_returns.index[0], sessions[1])
        self.assertAlmostEqual(benchmark_returns.iloc[0], 0.01)
        self.assertAlmostEqual(metrics["benchmark_mean_daily_return"], 0.01)

    def test_predictive_label_is_separate_from_portfolio_returns(self) -> None:
        factor, price_panel, label, exposures = _fixture()
        config = BacktestConfig(
            min_stocks=6,
            n_groups=3,
            pure_mode="none",
            portfolio_mode="next_open_daily",
            cost_bps=10.0,
        )
        baseline = run_single_factor_backtest(
            factor=factor,
            label=label,
            exposures=exposures,
            price_panel=price_panel,
            metadata={"factor_name": "fixture", "label_horizon": 5},
            config=config,
        )
        reversed_label = -label
        changed = run_single_factor_backtest(
            factor=factor,
            label=reversed_label,
            exposures=exposures,
            price_panel=price_panel,
            metadata={"factor_name": "fixture", "label_horizon": 5},
            config=config,
        )

        self.assertAlmostEqual(
            baseline["metrics"]["quick_rank_ic"]["mean_ic"], -1.0
        )
        self.assertAlmostEqual(
            changed["metrics"]["quick_rank_ic"]["mean_ic"], 1.0
        )
        pd.testing.assert_frame_equal(
            baseline["tables"]["long_short_daily"],
            changed["tables"]["long_short_daily"],
        )
        self.assertEqual(
            baseline["metrics"]["group_backtest"]["portfolio_return_horizon_sessions"],
            1.0,
        )
        self.assertEqual(
            baseline["metrics"]["group_backtest"]["benchmark_source"],
            "unavailable",
        )
        self.assertEqual(
            baseline["metrics"]["legacy_group_backtest"]["benchmark_source"],
            "equal_weight_universe_forward_label",
        )


if __name__ == "__main__":
    unittest.main()
