from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.us_universe_300_pilot import filter_invalid_raw_bars, select_universe_records, quarantine_research_rows
from factors_store.datahub.panel import normalize_alpaca_bars, save_panel, validate_panel
from factors_store.data import build_data
from factors_store.llm_refine.parsing.expression_engine import WideExpressionEngine


def _record(symbol: str, name: str, asset_id: str) -> dict[str, object]:
    return {
        "asset_id": asset_id,
        "symbol": symbol,
        "name": name,
        "exchange": "NYSE",
        "status": "active",
        "asset_class": "us_equity",
        "tradable": True,
        "marginable": True,
        "shortable": True,
        "fractionable": True,
        "borrow_status": "easy_to_borrow",
        "attributes": ["has_options"],
    }


class ExpandedUniverseSelectionTests(unittest.TestCase):
    def test_selection_is_deterministic_and_does_not_confuse_united_with_unit(self) -> None:
        records = [
            _record("UAL", "United Airlines Holdings, Inc.", "1"),
            _record("PLN", "Plain Common Stock", "2"),
            _record("UNIT", "Example Acquisition Units", "3"),
            _record("ETF", "Example Market ETF", "4"),
        ]
        first, diagnostics = select_universe_records(records, size=2, seed="fixture")
        second, _ = select_universe_records(reversed(records), size=2, seed="fixture")

        self.assertEqual([row["symbol"] for row in first], [row["symbol"] for row in second])
        self.assertEqual({row["symbol"] for row in first}, {"UAL", "PLN"})
        self.assertEqual(diagnostics["eligible_records"], 2)

    def test_non_common_security_shapes_are_excluded(self) -> None:
        records = [
            _record("GOOD", "Example Corporation Common Stock", "1"),
            _record("ADR", "Example Corporation American Depositary Shares", "2"),
            _record("LP", "Example Resources L.P.", "3"),
            _record("PREF", "Example Corporation Preferred Stock", "4"),
        ]
        selected, diagnostics = select_universe_records(records, size=10, seed="fixture")

        self.assertEqual([row["symbol"] for row in selected], ["GOOD"])
        self.assertEqual(diagnostics["eligible_records"], 1)

    def test_invalid_provider_bar_is_dropped_without_vwap_fabrication(self) -> None:
        index = pd.MultiIndex.from_tuples(
            [
                ("GOOD", pd.Timestamp("2024-01-02", tz="UTC")),
                ("GOOD", pd.Timestamp("2024-01-03", tz="UTC")),
            ],
            names=["symbol", "timestamp"],
        )
        raw = pd.DataFrame(
            {
                "open": [10.0, 11.0],
                "high": [12.0, 12.0],
                "low": [9.0, 10.0],
                "close": [11.0, 11.5],
                "volume": [100.0, 200.0],
                "vwap": [0.0, 11.25],
            },
            index=index,
        )

        clean, diagnostics = filter_invalid_raw_bars(raw)

        self.assertEqual(len(clean), 1)
        self.assertEqual(clean.iloc[0]["vwap"], 11.25)
        self.assertEqual(diagnostics["invalid_row_count"], 1)
        self.assertEqual(diagnostics["reason_counts"]["nonpositive_vwap"], 1)
        self.assertEqual(diagnostics["reason_counts"]["low_above_price"], 1)

    def test_nullable_vwap_preserves_ohlcv_and_survives_factor_roundtrip(self) -> None:
        index = pd.MultiIndex.from_product(
            [["GOOD"], pd.date_range("2024-01-02 05:00", periods=5, tz="UTC")],
            names=["symbol", "timestamp"],
        )
        raw = pd.DataFrame({"open": 10., "high": 12., "low": 9., "close": 11.,
                            "volume": 100., "vwap": [10., 0., np.inf, 15., 11.]}, index=index)
        clean, diagnostics = filter_invalid_raw_bars(raw, allow_missing_vwap=True)
        self.assertEqual(len(clean), 5)
        self.assertEqual(diagnostics["vwap_values_masked"], 3)
        pd.testing.assert_frame_equal(clean.drop(columns="vwap"), raw.drop(columns="vwap"))
        panel = normalize_alpaca_bars(clean, allow_missing_vwap=True)
        with self.assertRaises(ValueError):
            validate_panel(panel)  # Legacy strict mode unchanged.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "panel.parquet"
            save_panel(panel, path, allow_missing_vwap=True)
            pd.testing.assert_frame_equal(pd.read_parquet(path), panel)
            data = build_data(path, apply_filters=False, infer_cap_fields=False)
            engine = WideExpressionEngine(data)
            result = engine.evaluate_series("div(vwap, close)")
            self.assertEqual(result.isna().sum(), 3)
            self.assertTrue(engine.evaluate_series("ts_mean(vwap, 2)").iloc[1:].isna().all())
            self.assertTrue(engine.evaluate_series("div(open, close)").notna().all())

    def test_nullable_vwap_does_not_relax_price_validation(self) -> None:
        index = pd.MultiIndex.from_product([[pd.Timestamp("2024-01-02")], ["BAD"]],
                                           names=["datetime", "instrument"])
        good = pd.DataFrame({"open": 10., "high": 12., "low": 9., "close": 11.,
                             "volume": 100., "vwap": np.nan}, index=index)
        for field, value in [("open", 0.), ("close", np.nan), ("high", 8.), ("volume", -1.)]:
            bad = good.copy(); bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_panel(bad, allow_missing_vwap=True)
            clean, diagnostics = filter_invalid_raw_bars(bad, allow_missing_vwap=True)
            self.assertTrue(clean.empty)
            self.assertEqual(diagnostics["invalid_row_count"], 1)

    def test_identity_boundaries_and_anomaly_are_quarantined_without_splicing(self) -> None:
        index = pd.MultiIndex.from_tuples([
            (pd.Timestamp("2022-10-19"), "PRME"), (pd.Timestamp("2022-10-20"), "PRME"),
            (pd.Timestamp("2025-05-06"), "LION"), (pd.Timestamp("2025-05-07"), "LION"),
            (pd.Timestamp("2022-08-30"), "UBS"), (pd.Timestamp("2022-08-31"), "UBS"),
        ], names=["datetime", "instrument"])
        original = pd.DataFrame({"close": np.arange(6.)}, index=index)
        kept, excluded = quarantine_research_rows(original)
        self.assertEqual(len(excluded), 3)
        self.assertEqual(kept["close"].tolist(), [1., 3., 5.])
        self.assertEqual(excluded["close"].tolist(), [0., 2., 4.])
        self.assertEqual(len(original), 6)


if __name__ == "__main__":
    unittest.main()
