#!/usr/bin/env python3
'''Freeze, download, and validate the expanded US engineering universe.'''

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import numpy as np
import pandas as pd

from factors_store.datahub.alpaca import AlpacaDataError, fetch_daily_stock_bars
from factors_store.datahub.panel import file_sha256, normalize_alpaca_bars, save_panel, validate_panel


DEFAULT_MANIFEST = PROJECT_ROOT / "config" / "us_universe_300.json"
DEFAULT_PANEL = PROJECT_ROOT / "data" / "us" / "alpaca_sip_daily_us300_2018_2025.parquet"
DEFAULT_START = "2018-01-01"
DEFAULT_END = "2025-12-31"
DEFAULT_SIZE = 300
DEFAULT_BATCH_SIZE = 25
SELECTION_SEED = "alpharefinery-us300-v1"
ALLOWED_EXCHANGES = ("NASDAQ", "NYSE", "AMEX")
EXCLUDED_NAME_PATTERNS = (
    r"\bETF\b",
    r"\bETN\b",
    r"\bEXCHANGE[- ]TRADED\b",
    r"\bFUND\b",
    r"\bWARRANTS?\b",
    r"\bRIGHTS?\b",
    r"\bUNITS?\b",
    r"\bPREFERRED\b",
    r"\bDEPOSITAR(?:Y|IES)\b",
    r"\bDEPOSITOR(?:Y|IES)\b",
    r"\bADR\b",
    r"\bADS\b",
    r"\bACQUISITION CORP(?:ORATION)?\b",
    r"\bBLANK CHECK\b",
    r"\bSPAC\b",
    r"\bLIMITED PARTNERS?(?:HIP)?\b",
    r"(?:^|[\s,])L\.?P\.?(?:$|[\s,])",
    r"\bBENEFICIAL INTEREST\b",
    r"\bORDINARY SHARES?\b",
    r"\bCOMMON SHARES?\b",
    r"\bINCOME SHARES?\b",
    r"\bNOTES? DUE\b",
    r"\bDEBENTURES?\b",
)


def _enum_value(value: object) -> str:
    return str(getattr(value, "value", value))


def _load_credential_file(path: str | Path) -> None:
    '''Load only Alpaca credentials without evaluating shell syntax.'''

    env_path = Path(path)
    if not env_path.exists():
        return
    allowed = {"ALPACA_API_KEY", "ALPACA_SECRET_KEY"}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if separator and key in allowed:
            os.environ.setdefault(key, value.strip().strip("'\""))


def _write_json(path: str | Path, payload: object) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    return output


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return str(value)
    return value


def _sha256_json(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for position in range(0, len(values), size):
        yield values[position : position + size]


def _asset_record(asset: object) -> dict[str, object]:
    return {
        "asset_id": str(getattr(asset, "id", "")),
        "symbol": str(getattr(asset, "symbol", "")).upper(),
        "name": str(getattr(asset, "name", "")),
        "exchange": _enum_value(getattr(asset, "exchange", "")).upper(),
        "status": _enum_value(getattr(asset, "status", "")).lower(),
        "asset_class": _enum_value(getattr(asset, "asset_class", "")).lower(),
        "tradable": bool(getattr(asset, "tradable", False)),
        "marginable": bool(getattr(asset, "marginable", False)),
        "shortable": bool(getattr(asset, "shortable", False)),
        "fractionable": bool(getattr(asset, "fractionable", False)),
        "borrow_status": _enum_value(getattr(asset, "borrow_status", "")).lower(),
        "attributes": sorted(str(value).lower() for value in (getattr(asset, "attributes", None) or [])),
    }


def _name_exclusion(name: str) -> str | None:
    upper_name = str(name).upper()
    return next((pattern for pattern in EXCLUDED_NAME_PATTERNS if re.search(pattern, upper_name)), None)


def _eligible_asset(record: dict[str, object]) -> bool:
    attributes = set(record["attributes"])
    return bool(
        record["status"] == "active"
        and record["asset_class"] == "us_equity"
        and record["exchange"] in ALLOWED_EXCHANGES
        and record["tradable"]
        and record["marginable"]
        and record["shortable"]
        and record["fractionable"]
        and record["borrow_status"] == "easy_to_borrow"
        and "has_options" in attributes
        and re.fullmatch(r"[A-Z]{1,5}", str(record["symbol"])) is not None
        and _name_exclusion(str(record["name"])) is None
    )


def select_universe_records(
    records: Iterable[dict[str, object]],
    *,
    size: int = DEFAULT_SIZE,
    seed: str = SELECTION_SEED,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    '''Apply the frozen metadata rule and select by a deterministic hash.'''

    materialized = [dict(record) for record in records]
    eligible = [record for record in materialized if _eligible_asset(record)]
    for record in eligible:
        record["selection_key"] = hashlib.sha256(
            f"{seed}|{record['asset_id']}|{record['symbol']}".encode("utf-8")
        ).hexdigest()
    eligible.sort(key=lambda record: (str(record["selection_key"]), str(record["symbol"])))
    selected = eligible[: int(size)]
    for rank, record in enumerate(selected, start=1):
        record["selection_rank"] = rank

    excluded_by_name = Counter(
        reason
        for record in materialized
        if (reason := _name_exclusion(str(record.get("name", "")))) is not None
    )
    diagnostics = {
        "active_asset_records": len(materialized),
        "eligible_records": len(eligible),
        "selected_records": len(selected),
        "eligible_exchange_counts": dict(Counter(str(record["exchange"]) for record in eligible)),
        "selected_exchange_counts": dict(Counter(str(record["exchange"]) for record in selected)),
        "name_exclusion_counts_all_active_assets": dict(sorted(excluded_by_name.items())),
    }
    return selected, diagnostics


def freeze_universe(args: argparse.Namespace) -> int:
    _load_credential_file(args.env_file)
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest
    except ImportError as exc:
        raise AlpacaDataError("alpaca-py is required; install the us-data project extra") from exc

    api_key = os.environ.get("ALPACA_API_KEY", "").strip()
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise AlpacaDataError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")
    client = TradingClient(api_key, secret_key)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    assets = client.get_all_assets(
        GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
    )
    records = [_asset_record(asset) for asset in assets]
    selected, diagnostics = select_universe_records(records, size=args.size, seed=args.seed)
    if len(selected) != args.size:
        raise RuntimeError(f"selection produced {len(selected)} assets; requested {args.size}")

    snapshot_records = sorted(records, key=lambda record: (str(record["symbol"]), str(record["asset_id"])))
    manifest = {
        "version": 1,
        "universe_id": "us_current_survivors_300_v1",
        "provider": "alpaca_assets",
        "retrieved_at_utc": retrieved_at,
        "selection_frozen_before_factor_evaluation": True,
        "survivor_conditioned": True,
        "point_in_time_historical_membership": False,
        "target_size": int(args.size),
        "selection_seed": args.seed,
        "selection_order": "ascending sha256(seed|alpaca_asset_uuid|symbol)",
        "selection_rule": {
            "status": "active",
            "asset_class": "us_equity",
            "allowed_exchanges": list(ALLOWED_EXCHANGES),
            "required_boolean_flags": ["tradable", "marginable", "shortable", "fractionable"],
            "required_borrow_status": "easy_to_borrow",
            "required_attribute": "has_options",
            "symbol_regex": "^[A-Z]{1,5}$",
            "excluded_name_patterns": list(EXCLUDED_NAME_PATTERNS),
        },
        "limitations": [
            "The universe uses a current active-asset snapshot and is survivor-conditioned for 2018-2025.",
            "Alpaca asset metadata does not provide a reliable common-stock or sector taxonomy.",
            "Name filters reduce obvious ETFs, depositary receipts, preferreds, warrants, units, partnerships, and SPACs but cannot guarantee perfect security-type classification.",
            "The deterministic hash sample is not liquidity-weighted, capitalization-weighted, or sector-stratified.",
        ],
        "asset_snapshot_sha256": _sha256_json(snapshot_records),
        "selected_symbols_sha256": _sha256_json([record["symbol"] for record in selected]),
        "diagnostics": diagnostics,
        "assets": selected,
    }
    output = _write_json(args.output, manifest)
    print(f"saved_universe_manifest={output}")
    print(
        f"selected={len(selected)} eligible={diagnostics['eligible_records']} "
        f"exchanges={diagnostics['selected_exchange_counts']}"
    )
    return 0


def _load_manifest(path: str | Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    assets = list(manifest.get("assets") or [])
    if not assets:
        raise ValueError("universe manifest contains no assets")
    symbols = [str(item["symbol"]) for item in assets]
    if len(symbols) != len(set(symbols)):
        raise ValueError("universe manifest contains duplicate symbols")
    return manifest


def _calendar_sessions(client: object, *, start: str, end: str) -> list[str]:
    from alpaca.trading.requests import GetCalendarRequest

    rows = client.get_calendar(
        GetCalendarRequest(start=date.fromisoformat(start), end=date.fromisoformat(end))
    )
    return [str(row.date) for row in rows]


def filter_invalid_raw_bars(
    frame: pd.DataFrame, *, allow_missing_vwap: bool = False
) -> tuple[pd.DataFrame, dict[str, object]]:
    '''Remove invalid provider rows without filling any price or VWAP value.'''

    work = frame.reset_index()
    fields = ("open", "high", "low", "close", "volume", "vwap")
    numeric = work.loc[:, fields].apply(pd.to_numeric, errors="coerce")
    finite = pd.DataFrame(
        np.isfinite(numeric.to_numpy(dtype=float)),
        index=numeric.index,
        columns=numeric.columns,
    )
    required = [field for field in fields if field != "vwap" or not allow_missing_vwap]
    prices = [field for field in ("open", "high", "low", "close", "vwap")
              if field != "vwap" or not allow_missing_vwap]
    reason_masks: dict[str, pd.Series] = {
        "non_finite_required_value": ~finite[required].all(axis=1),
        "nonpositive_open": numeric["open"] <= 0,
        "nonpositive_high": numeric["high"] <= 0,
        "nonpositive_low": numeric["low"] <= 0,
        "nonpositive_close": numeric["close"] <= 0,
        "negative_volume": numeric["volume"] < 0,
        "high_below_price": numeric["high"] + 1e-8
        < numeric[prices].max(axis=1),
        "low_above_price": numeric["low"] - 1e-8
        > numeric[prices].min(axis=1),
    }
    if not allow_missing_vwap:
        reason_masks["nonpositive_vwap"] = numeric["vwap"] <= 0
    invalid = pd.Series(False, index=work.index)
    for mask in reason_masks.values():
        invalid |= mask.fillna(True)

    symbol_col = "symbol" if "symbol" in work else "instrument"
    timestamp_col = "timestamp" if "timestamp" in work else "datetime"
    examples = []
    for index in work.index[invalid][:100]:
        examples.append(
            {
                "symbol": str(work.at[index, symbol_col]),
                "timestamp": str(work.at[index, timestamp_col]),
                "reasons": [name for name, mask in reason_masks.items() if bool(mask.loc[index])],
                "values": {field: float(numeric.at[index, field]) for field in fields},
            }
        )
    diagnostics = {
        "invalid_row_count": int(invalid.sum()),
        "reason_counts": {
            name: int(mask.fillna(True).sum()) for name, mask in reason_masks.items() if mask.fillna(True).any()
        },
        "examples": examples,
        "policy": "drop complete invalid row; do not fill or fabricate any field",
    }
    clean = frame.copy()
    if allow_missing_vwap:
        bad_vwap = (~finite["vwap"] | (numeric["vwap"] <= 0)
                    | (numeric["vwap"] < numeric["low"] - 1e-8)
                    | (numeric["vwap"] > numeric["high"] + 1e-8))
        clean.loc[bad_vwap.to_numpy(), "vwap"] = np.nan
        diagnostics["vwap_values_masked"] = int(bad_vwap.sum())
        diagnostics["policy"] = "reject invalid OHLCV; mask invalid VWAP independently"
    return clean.loc[~invalid.to_numpy()].copy(), diagnostics


def download(args: argparse.Namespace) -> int:
    manifest = _load_manifest(args.manifest)
    symbols = [str(item["symbol"]) for item in manifest["assets"]]
    _load_credential_file(args.env_file)
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient
    except ImportError as exc:
        raise AlpacaDataError("alpaca-py is required; install the us-data project extra") from exc

    api_key = os.environ.get("ALPACA_API_KEY", "").strip()
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise AlpacaDataError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")

    data_client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    original_get = data_client.get
    http_request_count = 0

    def counted_get(*positional: object, **keywords: object):
        nonlocal http_request_count
        http_request_count += 1
        return original_get(*positional, **keywords)

    data_client.get = counted_get  # type: ignore[method-assign]
    started = time.perf_counter()
    panels: list[pd.DataFrame] = []
    batches: list[dict[str, object]] = []
    failed_symbols: set[str] = set()
    for batch_number, batch_symbols in enumerate(_chunks(symbols, args.batch_size), start=1):
        before_requests = http_request_count
        batch_started = time.perf_counter()
        record: dict[str, object] = {
            "batch": batch_number,
            "requested_symbols": batch_symbols,
        }
        try:
            raw = fetch_daily_stock_bars(
                symbols=batch_symbols,
                start=args.start,
                end=args.end,
                feed=args.feed,
                adjustment=args.adjustment,
                client=data_client,
            )
            clean_raw, invalid_bars = filter_invalid_raw_bars(raw)
            panel = normalize_alpaca_bars(clean_raw)
            coverage = validate_panel(panel, expected_symbols=batch_symbols)
            panels.append(panel)
            missing = list(coverage["missing_symbols"])
            failed_symbols.update(missing)
            record.update(
                {
                    "status": "ok" if not missing else "partial",
                    "rows": int(coverage["row_count"]),
                    "observed_symbols": int(coverage["symbol_count"]),
                    "missing_symbols": missing,
                    "invalid_bars_removed": invalid_bars,
                }
            )
        except Exception as exc:
            failed_symbols.update(batch_symbols)
            record.update(
                {
                    "status": "failed",
                    "rows": 0,
                    "observed_symbols": 0,
                    "missing_symbols": batch_symbols,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        record["http_requests"] = http_request_count - before_requests
        record["duration_seconds"] = round(time.perf_counter() - batch_started, 6)
        batches.append(record)
        print(
            f"batch={batch_number} status={record['status']} rows={record['rows']} "
            f"http_requests={record['http_requests']}"
        )

    failed_batches = [record for record in batches if record["status"] == "failed"]
    if failed_batches:
        failure_path = Path(args.output).with_suffix(".failed_download.json")
        _write_json(
            failure_path,
            {
                "provider": "alpaca",
                "feed": args.feed,
                "adjustment": args.adjustment,
                "requested_start": args.start,
                "requested_end": args.end,
                "market_data_http_request_count": http_request_count,
                "batches": batches,
                "canonical_panel_written": False,
            },
        )
        raise RuntimeError(
            f"one or more Alpaca batches failed; canonical panel was not written; details={failure_path}"
        )
    if not panels:
        raise RuntimeError("Alpaca returned no usable batches; no panel was written")
    panel = pd.concat(panels).sort_index()
    if not panel.index.is_unique:
        duplicates = int(panel.index.duplicated(keep=False).sum())
        raise RuntimeError(f"downloaded batches contain {duplicates} duplicate index rows")

    output = Path(args.output)
    save_panel(panel, output)
    trading_client = TradingClient(api_key, secret_key)
    sessions = _calendar_sessions(trading_client, start=args.start, end=args.end)
    elapsed = time.perf_counter() - started
    coverage = validate_panel(panel, expected_symbols=symbols)
    metadata = {
        "version": 1,
        "provider": "alpaca",
        "feed": args.feed,
        "adjustment": args.adjustment,
        "frequency": "daily",
        "requested_start": args.start,
        "requested_end": args.end,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "universe_manifest": str(Path(args.manifest)),
        "universe_manifest_sha256": file_sha256(args.manifest),
        "requested_symbol_count": len(symbols),
        "observed_symbol_count": int(coverage["symbol_count"]),
        "missing_symbols": sorted(failed_symbols | set(coverage["missing_symbols"])),
        "row_count": int(coverage["row_count"]),
        "observed_start": coverage["start"],
        "observed_end": coverage["end"],
        "panel_sha256": file_sha256(output),
        "panel_file_bytes": output.stat().st_size,
        "batch_size": int(args.batch_size),
        "batch_count": len(batches),
        "market_data_http_request_count": int(http_request_count),
        "reference_request_count": 1,
        "download_duration_seconds": round(elapsed, 6),
        "invalid_bar_rows_removed": int(
            sum(
                int(dict(record.get("invalid_bars_removed") or {}).get("invalid_row_count", 0))
                for record in batches
            )
        ),
        "batches": batches,
        "authoritative_calendar": {
            "provider": "alpaca_trading_calendar",
            "session_count": len(sessions),
            "sessions": sessions,
        },
    }
    metadata_path = Path(args.metadata) if args.metadata else output.with_suffix(".metadata.json")
    _write_json(metadata_path, metadata)
    print(f"saved_panel={output}")
    print(f"saved_metadata={metadata_path}")
    print(
        f"rows={len(panel)} observed_symbols={coverage['symbol_count']} "
        f"missing_symbols={len(metadata['missing_symbols'])} requests={http_request_count}"
    )
    return 0


def _date_strings(values: pd.DatetimeIndex) -> list[str]:
    return [str(value.date()) for value in values]


def audit(args: argparse.Namespace) -> int:
    panel_path = Path(args.panel)
    metadata_path = Path(args.metadata) if args.metadata else panel_path.with_suffix(".metadata.json")
    manifest = _load_manifest(args.manifest)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    panel = pd.read_parquet(panel_path).sort_index()
    symbols = [str(item["symbol"]) for item in manifest["assets"]]
    contract = validate_panel(panel, expected_symbols=symbols,
                              allow_missing_vwap=bool(metadata.get("allow_missing_vwap", False)))

    calendar = pd.DatetimeIndex(
        pd.to_datetime(metadata["authoritative_calendar"]["sessions"])
    ).sort_values()
    calendar.name = "datetime"
    observed_dates = pd.DatetimeIndex(panel.index.get_level_values("datetime").unique()).sort_values()
    whole_missing = calendar.difference(observed_dates)
    unexpected = observed_dates.difference(calendar)
    counts_by_date = panel.groupby(level="datetime").size().reindex(calendar, fill_value=0)

    symbol_rows: list[dict[str, object]] = []
    all_stock_specific_missing = 0
    for symbol in symbols:
        try:
            symbol_dates = pd.DatetimeIndex(panel.xs(symbol, level="instrument").index).sort_values().unique()
        except KeyError:
            symbol_dates = pd.DatetimeIndex([])
        if len(symbol_dates):
            lifetime_grid = calendar[(calendar >= symbol_dates.min()) & (calendar <= symbol_dates.max())]
            missing_within = lifetime_grid.difference(symbol_dates)
            after_last = calendar[calendar > symbol_dates.max()]
            before_first = calendar[calendar < symbol_dates.min()]
        else:
            lifetime_grid = pd.DatetimeIndex([])
            missing_within = pd.DatetimeIndex([])
            before_first = calendar
            after_last = pd.DatetimeIndex([])
        all_stock_specific_missing += len(missing_within)
        symbol_rows.append(
            {
                "symbol": symbol,
                "observed_sessions": len(symbol_dates),
                "first_observation": str(symbol_dates.min().date()) if len(symbol_dates) else None,
                "last_observation": str(symbol_dates.max().date()) if len(symbol_dates) else None,
                "pre_first_observation_sessions": len(before_first),
                "post_last_observation_sessions": len(after_last),
                "expected_sessions_between_first_and_last": len(lifetime_grid),
                "stock_specific_missing_sessions": len(missing_within),
                "stock_specific_missing_dates": _date_strings(missing_within),
                "within_observed_span_coverage": (
                    float(len(symbol_dates) / len(lifetime_grid)) if len(lifetime_grid) else None
                ),
            }
        )

    close_wide = panel["close"].unstack("instrument").reindex(calendar)
    close_returns = close_wide.pct_change(fill_method=None)
    jump_rows = (
        close_returns.where(close_returns.abs() >= args.jump_threshold)
        .stack(future_stack=True)
        .dropna()
        .rename("close_return")
        .reset_index()
    )
    jump_rows["abs_close_return"] = jump_rows["close_return"].abs()
    jump_rows = jump_rows.sort_values("abs_close_return", ascending=False)

    intraday_ratio = panel["high"].divide(panel["low"])
    intraday_rows = (
        intraday_ratio[intraday_ratio >= args.intraday_ratio_threshold]
        .rename("high_low_ratio")
        .reset_index()
        .sort_values("high_low_ratio", ascending=False)
    )
    zero_volume = panel.index[panel["volume"].eq(0)]
    report = {
        "version": 1,
        "panel_path": str(panel_path),
        "panel_sha256": file_sha256(panel_path),
        "panel_file_bytes": panel_path.stat().st_size,
        "universe_manifest": str(Path(args.manifest)),
        "universe_manifest_sha256": file_sha256(args.manifest),
        "contract_validation": contract,
        "duplicate_index_rows": int(panel.index.duplicated(keep=False).sum()),
        "authoritative_calendar": {
            "provider": metadata["authoritative_calendar"]["provider"],
            "session_count": len(calendar),
            "first_session": str(calendar.min().date()),
            "last_session": str(calendar.max().date()),
            "missing_whole_sessions": _date_strings(whole_missing),
            "unexpected_panel_sessions": _date_strings(unexpected),
        },
        "daily_cross_section": {
            "min": int(counts_by_date.min()),
            "median": float(counts_by_date.median()),
            "max": int(counts_by_date.max()),
            "mean": float(counts_by_date.mean()),
            "first_full_300_session": (
                str(counts_by_date[counts_by_date == len(symbols)].index.min().date())
                if (counts_by_date == len(symbols)).any()
                else None
            ),
        },
        "missingness": {
            "requested_symbols": len(symbols),
            "observed_symbols": int(contract["symbol_count"]),
            "symbols_with_no_bars": list(contract["missing_symbols"]),
            "stock_specific_missing_sessions_within_observed_spans": all_stock_specific_missing,
            "by_symbol": symbol_rows,
        },
        "values": {
            "missing_required_values": contract["missing_values"],
            "zero_volume_rows": len(zero_volume),
            "zero_volume_examples": [
                {"date": str(index[0].date()), "symbol": str(index[1])}
                for index in zero_volume[:50]
            ],
            "jump_threshold_abs_close_return": float(args.jump_threshold),
            "suspicious_close_jump_count": len(jump_rows),
            "suspicious_close_jumps_top": jump_rows.head(100).to_dict(orient="records"),
            "intraday_high_low_ratio_threshold": float(args.intraday_ratio_threshold),
            "suspicious_intraday_ratio_count": len(intraday_rows),
            "suspicious_intraday_ratios_top": intraday_rows.head(100).to_dict(orient="records"),
        },
        "retrieval": {
            "feed": metadata["feed"],
            "adjustment": metadata["adjustment"],
            "batch_count": metadata["batch_count"],
            "market_data_http_request_count": metadata["market_data_http_request_count"],
            "reference_request_count": metadata["reference_request_count"],
            "download_duration_seconds": metadata["download_duration_seconds"],
            "failed_or_missing_symbols": metadata["missing_symbols"],
            "invalid_bar_rows_removed": metadata.get("invalid_bar_rows_removed", 0),
        },
        "interpretation": {
            "missing_prices_filled": False,
            "returns_fabricated": False,
            "pre_first_observation_is_not_assumed_to_be_pre_ipo": True,
            "split_adjustment_is_provider_supplied": True,
            "dividend_adjustment_applied": False,
            "anomaly_thresholds_are_diagnostics_not_automatic_edits": True,
        },
    }
    output = Path(args.output) if args.output else panel_path.with_suffix(".validation.json")
    _write_json(output, report)
    print(f"saved_validation={output}")
    print(
        f"sessions={len(calendar)} whole_missing={len(whole_missing)} "
        f"observed_symbols={contract['symbol_count']} no_bars={len(contract['missing_symbols'])} "
        f"stock_specific_missing={all_stock_specific_missing} jumps={len(jump_rows)}"
    )
    return 0


# Targeted, evidence-dated exclusions only; see docs/us_research_reliability.md.
# Do not join pre-IPO/reused tickers or unverified corporate-action histories.
IDENTITY_STARTS = {
    "PRME": "2022-10-20", "LION": "2025-05-07", "BV": "2018-06-28",
    "CAI": "2025-06-18", "WLTH": "2025-12-12", "BHVN": "2022-10-04",
}


def quarantine_research_rows(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = panel.index.get_level_values("datetime")
    symbols = panel.index.get_level_values("instrument")
    reasons = pd.Series("", index=panel.index)
    for symbol, start in IDENTITY_STARTS.items():
        reasons.loc[(symbols == symbol) & (dates < pd.Timestamp(start))] = "unverified_pre_current_identity"
    reasons.loc[(symbols == "UBS") & (dates == pd.Timestamp("2022-08-30"))] = "unresolved_low_price_anomaly"
    excluded = reasons.ne("")
    return panel.loc[~excluded].copy(), panel.loc[excluded].assign(quarantine_reason=reasons[excluded])


def repair(args: argparse.Namespace) -> int:
    """Rebuild separately from frozen bars plus bounded, cached missing-bar evidence."""
    if args.output.resolve() in {args.panel.resolve(), args.source_cache.resolve()}:
        raise ValueError("repair output must be separate from input evidence")
    original = pd.read_parquet(args.panel)
    metadata = json.loads(args.panel.with_suffix(".metadata.json").read_text())
    validation = json.loads(args.panel.with_suffix(".validation.json").read_text())
    manifest = _load_manifest(args.manifest)
    if file_sha256(args.panel) != metadata["panel_sha256"]:
        raise ValueError("source panel checksum mismatch")
    if file_sha256(args.manifest) != metadata["universe_manifest_sha256"]:
        raise ValueError("frozen manifest checksum mismatch")
    if args.output.exists() or args.output.with_suffix(".metadata.json").exists():
        raise FileExistsError("repair output already exists; choose a fresh output path")
    affected = {r["symbol"] for r in validation["missingness"]["by_symbol"]
                if r["stock_specific_missing_sessions"]}
    affected.update(r["symbol"] for b in metadata["batches"]
                    for r in b["invalid_bars_removed"]["examples"])
    if not affected <= {r["symbol"] for r in manifest["assets"]}:
        raise ValueError("repair symbols must belong to the frozen manifest")
    cache = args.source_cache
    if not cache.exists():
        if not args.fetch_missing:
            raise FileNotFoundError("source cache absent; explicitly use --fetch-missing for bounded Alpaca reads")
        from alpaca.data.historical import StockHistoricalDataClient
        _load_credential_file(args.env_file)
        key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise AlpacaDataError("Alpaca credentials unavailable")
        client = StockHistoricalDataClient(key, secret)
        client._retry = 0
        original_get = client.get
        count = 0

        def bounded_get(*positional, **keywords):
            nonlocal count
            if count >= 15:
                raise RuntimeError("repair reached its 15-request bound")
            count += 1
            return original_get(*positional, **keywords)

        client.get = bounded_get
        started = time.perf_counter()
        raw = fetch_daily_stock_bars(symbols=sorted(affected), start=metadata["requested_start"],
                                    end=metadata["requested_end"], feed="sip", adjustment="split", client=client)
        ubs = fetch_daily_stock_bars(symbols=["UBS"], start="2022-08-29", end="2022-08-31",
                                    feed="sip", adjustment="split", client=client)
        raw = pd.concat([raw, ubs]).sort_index()
        cache.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(cache)
        _write_json(cache.with_suffix(".json"), {
            "symbols": sorted(affected), "start": metadata["requested_start"], "end": metadata["requested_end"],
            "additional_query": "UBS 2022-08-29 through 2022-08-31", "feed": "sip", "adjustment": "split",
            "http_requests": count, "retry_count": 0, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": time.perf_counter() - started, "sha256": file_sha256(cache),
        })
    cache_meta = json.loads(cache.with_suffix(".json").read_text())
    if file_sha256(cache) != cache_meta["sha256"]:
        raise ValueError("source cache checksum mismatch")
    clean, diagnostics = filter_invalid_raw_bars(pd.read_parquet(cache), allow_missing_vwap=True)
    normalized = normalize_alpaca_bars(clean, allow_missing_vwap=True)
    if not set(normalized.index.get_level_values("instrument")) <= {r["symbol"] for r in manifest["assets"]}:
        raise ValueError("cached symbols are outside the frozen universe")
    if not normalized.index.get_level_values("datetime").isin(
        pd.to_datetime(metadata["authoritative_calendar"]["sessions"])
    ).all():
        raise ValueError("cached dates are outside the frozen session grid")
    # A new response may revise historical bars: retain all frozen observations.
    additions = normalized.loc[~normalized.index.isin(original.index)]
    combined = pd.concat([original, additions]).sort_index()
    panel, quarantine = quarantine_research_rows(combined)
    save_panel(panel, args.output, allow_missing_vwap=True)
    quarantine.to_parquet(args.output.with_suffix(".quarantine.parquet"))
    overlap = normalized.index.intersection(original.index)
    revised = (normalized.loc[overlap].ne(original.loc[overlap])).any(axis=1)
    metadata.update({
        "version": 2, "parent_panel_sha256": file_sha256(args.panel), "panel_sha256": file_sha256(args.output),
        "row_count": len(panel), "panel_file_bytes": args.output.stat().st_size, "allow_missing_vwap": True,
        "repair": {"source_cache": str(cache), "source_cache_sha256": file_sha256(cache),
                   "source_request": cache_meta, "added_rows_before_quarantine": len(additions),
                   "source_revisions_not_applied": int(revised.sum()), "validation": diagnostics,
                   "quarantined_rows": len(quarantine),
                   "quarantine_sha256": file_sha256(args.output.with_suffix(".quarantine.parquet")),
                   "quarantine_by_symbol": quarantine.groupby(level="instrument").size().to_dict(),
                   "identity_starts": IDENTITY_STARTS},
    })
    _write_json(args.output.with_suffix(".metadata.json"), metadata)
    print(f"saved_panel={args.output} rows={len(panel)} added={len(additions)} quarantined={len(quarantine)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze_parser = subparsers.add_parser("freeze", help="freeze a current survivor-conditioned universe")
    freeze_parser.add_argument("--env-file", default=PROJECT_ROOT / "api_keys.env")
    freeze_parser.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    freeze_parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    freeze_parser.add_argument("--seed", default=SELECTION_SEED)
    freeze_parser.set_defaults(func=freeze_universe)

    download_parser = subparsers.add_parser("download", help="download the frozen universe in bounded batches")
    download_parser.add_argument("--env-file", default=PROJECT_ROOT / "api_keys.env")
    download_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    download_parser.add_argument("--output", type=Path, default=DEFAULT_PANEL)
    download_parser.add_argument("--metadata", type=Path)
    download_parser.add_argument("--start", default=DEFAULT_START)
    download_parser.add_argument("--end", default=DEFAULT_END)
    download_parser.add_argument("--feed", default="sip")
    download_parser.add_argument("--adjustment", default="split")
    download_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    download_parser.set_defaults(func=download)

    audit_parser = subparsers.add_parser("audit", help="audit the saved panel against the official session grid")
    audit_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    audit_parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    audit_parser.add_argument("--metadata", type=Path)
    audit_parser.add_argument("--output", type=Path)
    audit_parser.add_argument("--jump-threshold", type=float, default=0.5)
    audit_parser.add_argument("--intraday-ratio-threshold", type=float, default=1.5)
    audit_parser.set_defaults(func=audit)

    repair_parser = subparsers.add_parser("repair", help="rebuild separately from frozen data and cached evidence")
    repair_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    repair_parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    repair_parser.add_argument("--output", type=Path, required=True)
    repair_parser.add_argument("--source-cache", type=Path, required=True)
    repair_parser.add_argument("--fetch-missing", action="store_true")
    repair_parser.add_argument("--env-file", default=PROJECT_ROOT / "api_keys.env")
    repair_parser.set_defaults(func=repair)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if getattr(args, "batch_size", 1) <= 0:
        raise ValueError("batch-size must be positive")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
