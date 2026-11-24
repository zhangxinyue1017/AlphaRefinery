from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from factors_store.contract import observed_session_grid
from factors_store.eval import make_forward_return
from factors_store.llm_refine.core.models import LLMProposal
from factors_store.llm_refine.core.seed_loader import load_seed_pool
from factors_store.llm_refine.evaluation.preparation import _build_data_for_family
from factors_store.llm_refine.evaluation.window import _slice_factor_to_window
from factors_store.llm_refine.parsing.expression_engine import WideExpressionEngine


REPO_ROOT = Path(__file__).resolve().parents[1]
US_CONFIG = REPO_ROOT / "config" / "us_research_pilot.yaml"


def _close_series(
    sessions: pd.DatetimeIndex,
    instruments: tuple[str, ...] = ("AAA", "BBB"),
) -> pd.Series:
    index = pd.MultiIndex.from_product(
        [sessions, instruments], names=["datetime", "instrument"]
    )
    values = np.arange(100.0, 100.0 + len(index))
    return pd.Series(values, index=index, name="close")


def _panel(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [sessions, ("AAA", "BBB")], names=["datetime", "instrument"]
    )
    day = np.repeat(np.arange(len(sessions), dtype=float), 2)
    stock = np.tile(np.array([0.0, 10.0]), len(sessions))
    close = 100.0 + day + stock
    return pd.DataFrame(
        {
            "open": close - 0.25,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1_000.0 + 10.0 * day + stock,
            "vwap": close,
        },
        index=index,
    )


class TemporalIntegrityTests(unittest.TestCase):
    def test_non_session_calendar_gap_is_not_counted(self) -> None:
        sessions = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09"])
        price = _close_series(sessions, instruments=("AAA",))

        label = make_forward_return(price, horizon=1)

        friday = (pd.Timestamp("2024-01-05"), "AAA")
        monday = (pd.Timestamp("2024-01-08"), "AAA")
        expected = price.loc[monday] / price.loc[friday] - 1.0
        self.assertAlmostEqual(label.loc[friday], expected)

    def test_explicit_missing_exchange_session_is_not_skipped(self) -> None:
        sessions = pd.to_datetime(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        )
        # Jan 3 is an expected exchange session but the complete panel is absent.
        observed = sessions.delete(1)
        price = _close_series(observed, instruments=("AAA",))

        inferred = make_forward_return(price, horizon=1)
        explicit = make_forward_return(price, horizon=1, sessions=sessions)

        key = (pd.Timestamp("2024-01-02"), "AAA")
        self.assertTrue(np.isfinite(inferred.loc[key]))
        self.assertTrue(np.isnan(explicit.loc[key]))

    def test_stock_specific_missing_target_bar_is_not_replaced(self) -> None:
        sessions = pd.bdate_range("2024-01-02", periods=7)
        price = _close_series(sessions)
        missing_key = (sessions[5], "BBB")
        price = price.drop(index=missing_key)

        label = make_forward_return(price, horizon=5, sessions=sessions)
        start_a = (sessions[0], "AAA")
        start_b = (sessions[0], "BBB")

        self.assertTrue(np.isfinite(label.loc[start_a]))
        self.assertTrue(np.isnan(label.loc[start_b]))
        self.assertEqual(list(observed_session_grid(price.index)), list(sessions))

    def test_rolling_factor_uses_past_only_warmup_across_boundary(self) -> None:
        sessions = pd.bdate_range("2024-01-02", periods=12)
        panel = _panel(sessions)
        proposal = LLMProposal(
            parent_factor="alpha101.alpha003",
            diagnosed_weaknesses=(),
            refinement_rationale="fixture",
            candidates=(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            panel_path = Path(tmp) / "panel.parquet"
            panel.to_parquet(panel_path)
            seed_pool = load_seed_pool(US_CONFIG)
            defaults = dict(seed_pool.evaluation_defaults)
            defaults.update(
                {
                    "panel_path": str(panel_path),
                    "infer_cap_fields": False,
                    "use_proxy_exposures": False,
                    "enable_neutralization": False,
                }
            )
            seed_pool = replace(seed_pool, evaluation_defaults=defaults)
            data, meta, _settings = _build_data_for_family(
                seed_pool=seed_pool,
                family=seed_pool.get_family("open_volume_correlation"),
                proposal=proposal,
                start=str(sessions[5].date()),
                end=str(sessions[9].date()),
            )

        factor = WideExpressionEngine(data).evaluate_series("ts_mean(close, 3)")
        stage_factor = _slice_factor_to_window(
            factor,
            start=str(sessions[5].date()),
            end=str(sessions[9].date()),
        )
        actual = stage_factor.loc[(sessions[5], "AAA")]
        expected = panel["close"].unstack("instrument").loc[sessions[3:6], "AAA"].mean()

        mutated_data = dict(data)
        mutated_data["close"] = data["close"].copy()
        future_dates = mutated_data["close"].index.get_level_values("datetime") > sessions[5]
        mutated_data["close"].loc[future_dates] *= 100.0
        mutated_factor = WideExpressionEngine(mutated_data).evaluate_series(
            "ts_mean(close, 3)"
        )

        self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(mutated_factor.loc[(sessions[5], "AAA")], expected)
        self.assertEqual(data["close"].index.get_level_values("datetime").min(), sessions[0])
        self.assertEqual(data["close"].index.get_level_values("datetime").max(), sessions[9])
        self.assertEqual(meta["computation_rows"], 20)
        self.assertEqual(meta["rows_after_filter"], 10)

    def test_end_of_window_truncates_labels_and_future_mutation(self) -> None:
        sessions = pd.bdate_range("2024-01-02", periods=14)
        price = _close_series(sessions)
        start = sessions[2]
        end = sessions[9]

        baseline = make_forward_return(
            price,
            horizon=5,
            sessions=sessions,
            start=start,
            end=end,
        )
        mutated = price.copy()
        future_mask = mutated.index.get_level_values("datetime") > end
        mutated.loc[future_mask] *= 100.0
        after_mutation = make_forward_return(
            mutated,
            horizon=5,
            sessions=sessions,
            start=start,
            end=end,
        )

        pd.testing.assert_series_equal(baseline, after_mutation)
        valid_dates = baseline.dropna().index.get_level_values("datetime").unique()
        self.assertEqual(valid_dates.min(), sessions[2])
        self.assertEqual(valid_dates.max(), sessions[4])
        tail_dates = baseline.index.get_level_values("datetime") >= sessions[5]
        self.assertTrue(baseline.loc[tail_dates].isna().all())

    def test_session_aligned_returns_do_not_bridge_missing_bar(self) -> None:
        sessions = pd.bdate_range("2024-01-02", periods=4)
        panel = _panel(sessions).drop(index=(sessions[1], "BBB"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.parquet"
            panel.to_parquet(path)
            from factors_store.data import build_data

            data = build_data(path, infer_cap_fields=False)

        self.assertTrue(np.isnan(data["returns"].loc[(sessions[2], "BBB")]))
        self.assertTrue(np.isfinite(data["returns"].loc[(sessions[2], "AAA")]))


if __name__ == "__main__":
    unittest.main()
