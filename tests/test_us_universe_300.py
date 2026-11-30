from __future__ import annotations

import unittest

import pandas as pd

from scripts.us_universe_300_pilot import filter_invalid_raw_bars, select_universe_records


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


if __name__ == "__main__":
    unittest.main()
