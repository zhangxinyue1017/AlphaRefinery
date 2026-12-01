from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..quick_ic.evaluation import calc_grouped_returns, calc_ic, calc_icir, calc_rank_ic
from ..quick_ic.orthogonalize import gram_schmidt_orthogonalize


@dataclass
class BacktestConfig:
    min_stocks: int = 10
    winsorize: bool = False
    zscore: bool = False
    pure_mode: str = "partial"
    rolling_window: int = 60
    n_groups: int = 5
    long_group: int | None = None
    short_group: int | None = None
    cost_bps: float = 10.0
    portfolio_mode: str = "legacy_forward_label"
    enable_alphalens: bool = False
    alphalens_periods: Sequence[int] = field(default_factory=lambda: (1, 5, 10))
    alphalens_quantiles: int = 5
    alphalens_max_loss: float = 0.35


def winsorize_mad(
    factor: pd.Series,
    n_sigma: float = 3.0,
    eps: float = 1e-12,
) -> pd.Series:
    def _one_day(sub: pd.Series) -> pd.Series:
        sub = sub.replace([np.inf, -np.inf], np.nan)
        med = sub.median()
        mad = (sub - med).abs().median()
        if (not np.isfinite(mad)) or mad < eps:
            return sub
        half = n_sigma * 1.4826 * mad
        return sub.clip(lower=med - half, upper=med + half)

    return factor.groupby(level=0).transform(_one_day)


def zscore_cs(factor: pd.Series, eps: float = 1e-12) -> pd.Series:
    def _one_day(sub: pd.Series) -> pd.Series:
        sub = sub.replace([np.inf, -np.inf], np.nan)
        mu = sub.mean()
        sd = sub.std()
        if (not np.isfinite(sd)) or sd < eps:
            return sub - mu
        return (sub - mu) / sd

    return factor.groupby(level=0).transform(_one_day)


def period_summary(ic: pd.Series, freq: str) -> pd.DataFrame:
    clean = ic.dropna()
    if clean.empty:
        return pd.DataFrame(
            columns=["mean_ic", "std_ic", "icir", "positive_rate", "abs_mean_ic", "n_days"]
        )
    grouped = clean.groupby(clean.index.to_period(freq))
    out = pd.DataFrame(
        {
            "mean_ic": grouped.mean(),
            "std_ic": grouped.std(ddof=1),
            "positive_rate": grouped.apply(lambda x: float((x > 0).mean())),
            "abs_mean_ic": grouped.apply(lambda x: float(np.abs(x).mean())),
            "n_days": grouped.size().astype(int),
        }
    )
    out["icir"] = out["mean_ic"] / out["std_ic"]
    out.index = out.index.astype(str)
    return out.replace([np.inf, -np.inf], np.nan)


def rolling_summary(ic: pd.Series, window: int) -> pd.DataFrame:
    clean = ic.dropna().sort_index()
    if clean.empty:
        return pd.DataFrame(columns=["rolling_mean_ic", "rolling_icir", "rolling_positive_rate"])
    roll_mean = clean.rolling(window).mean()
    roll_std = clean.rolling(window).std(ddof=1)
    roll_pos = clean.gt(0).astype(float).rolling(window).mean()
    return pd.DataFrame(
        {
            "rolling_mean_ic": roll_mean,
            "rolling_icir": roll_mean / roll_std,
            "rolling_positive_rate": roll_pos,
        }
    ).replace([np.inf, -np.inf], np.nan)


def summarize_ic_profile(
    ic: pd.Series,
    rolling_window: int = 60,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = ic.dropna()
    monthly = period_summary(clean, "M")
    yearly = period_summary(clean, "Y")
    rolling = rolling_summary(clean, rolling_window)

    mean_ic = float(clean.mean()) if len(clean) else float("nan")
    std_ic = float(clean.std(ddof=1)) if len(clean) >= 2 else float("nan")
    out = {
        "mean_ic": mean_ic,
        "abs_mean_ic": float(np.abs(clean).mean()) if len(clean) else float("nan"),
        "std_ic": std_ic,
        "icir": float(calc_icir(clean)),
        "icir_ann": float(calc_icir(clean, annualize=True)),
        "win_rate": float((clean > 0).mean()) if len(clean) else float("nan"),
        "ic_positive_rate": float((clean > 0).mean()) if len(clean) else float("nan"),
        "t_stat": float(mean_ic / (std_ic / np.sqrt(len(clean))))
        if len(clean) >= 2 and np.isfinite(std_ic) and std_ic > 1e-12
        else float("nan"),
        "n_days_total": float(ic.shape[0]),
        "n_days_valid": float(clean.shape[0]),
        "first_valid_date": str(pd.Timestamp(clean.index.min()).date()) if len(clean) else "",
        "last_valid_date": str(pd.Timestamp(clean.index.max()).date()) if len(clean) else "",
        "monthly_positive_rate": float((monthly["mean_ic"] > 0).mean()) if len(monthly) else float("nan"),
        "yearly_positive_rate": float((yearly["mean_ic"] > 0).mean()) if len(yearly) else float("nan"),
        "best_month_mean_ic": float(monthly["mean_ic"].max()) if len(monthly) else float("nan"),
        "worst_month_mean_ic": float(monthly["mean_ic"].min()) if len(monthly) else float("nan"),
    }
    return out, monthly, yearly, rolling


def summarize_return_series(ret: pd.Series) -> dict[str, float]:
    clean = ret.dropna()
    if clean.empty:
        return {
            "mean_daily_return": float("nan"),
            "vol_daily": float("nan"),
            "ann_return": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": float("nan"),
            "n_days": 0.0,
        }
    nav = (1.0 + clean).cumprod()
    vol = float(clean.std(ddof=1)) if len(clean) >= 2 else float("nan")
    ann_return = float(nav.iloc[-1] ** (252.0 / len(clean)) - 1.0) if len(clean) else float("nan")
    sharpe = float(clean.mean() / vol * np.sqrt(252.0)) if np.isfinite(vol) and vol > 1e-12 else float("nan")
    drawdown = nav / nav.cummax() - 1.0
    return {
        "mean_daily_return": float(clean.mean()),
        "vol_daily": vol,
        "ann_return": ann_return,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "n_days": float(len(clean)),
    }


def assign_quantile_groups(
    factor: pd.Series,
    n_groups: int = 5,
    min_stocks: int = 10,
) -> pd.Series:
    df = factor.to_frame("factor").dropna()

    def _one_day(sub: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=sub.index, dtype=float)
        if len(sub) < max(min_stocks, n_groups):
            return out
        try:
            groups = pd.qcut(sub["factor"], q=n_groups, labels=False, duplicates="drop")
        except ValueError:
            return out
        out.loc[sub.index] = groups.astype(float) + 1.0
        return out

    return df.groupby(level=0, group_keys=False).apply(_one_day).rename("group")


def compute_long_short_backtest(
    factor: pd.Series,
    forward_returns: pd.Series,
    *,
    n_groups: int = 5,
    min_stocks: int = 10,
    long_group: int | None = None,
    short_group: int | None = None,
    cost_bps: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    group_labels = [f"G{i}" for i in range(1, n_groups + 1)]
    long_group = long_group or n_groups
    short_group = short_group or 1
    long_label = f"G{long_group}"
    short_label = f"G{short_group}"

    df = pd.DataFrame({"factor": factor, "ret": forward_returns}).dropna()
    if df.empty:
        empty_group_returns = pd.DataFrame(columns=group_labels, dtype=float)
        empty_group_returns.index.name = "datetime"
        empty_long_short = pd.DataFrame(
            columns=["long_short_gross", "turnover", "cost", "long_short_net", "gross_nav", "net_nav"],
            dtype=float,
        )
        empty_long_short.index.name = "datetime"
        empty_long_only = pd.DataFrame(
            columns=["long_only_gross", "turnover", "cost", "long_only_net", "gross_nav", "net_nav"],
            dtype=float,
        )
        empty_long_only.index.name = "datetime"
        empty_labels = pd.Series(dtype=object, name="group")
        empty_labels.index = pd.MultiIndex.from_arrays([[], []], names=["datetime", "instrument"])
        return empty_group_returns, empty_long_short, empty_long_only, empty_labels

    daily_group_returns: list[pd.Series] = []
    daily_stats: list[dict[str, float | str]] = []
    long_only_daily_stats: list[dict[str, float | str]] = []
    prev_weights = pd.Series(dtype=float)
    prev_long_only_weights = pd.Series(dtype=float)

    for dt, sub in df.groupby(level=0):
        row = {"datetime": dt}
        long_only_row = {"datetime": dt}
        group_ret = pd.Series(np.nan, index=group_labels, dtype=float)
        turnover = np.nan
        gross = np.nan
        long_only_turnover = np.nan
        long_only_gross = np.nan

        if len(sub) >= max(min_stocks, n_groups):
            try:
                group_ids = pd.qcut(sub["factor"], q=n_groups, labels=group_labels, duplicates="drop")
            except ValueError:
                group_ids = None
            if group_ids is not None:
                grouped = sub["ret"].groupby(group_ids, observed=True).mean()
                group_ret.loc[grouped.index.astype(str)] = grouped.astype(float)

                instrument_index = sub.index.get_level_values("instrument")
                weights = pd.Series(0.0, index=instrument_index, dtype=float)
                long_idx = group_ids[group_ids == long_label].index
                short_idx = group_ids[group_ids == short_label].index
                long_only_weights = pd.Series(0.0, index=instrument_index, dtype=float)
                if len(long_idx):
                    long_instruments = long_idx.get_level_values("instrument")
                    weights.loc[long_instruments] = 1.0 / len(long_idx)
                    long_only_weights.loc[long_instruments] = 1.0 / len(long_idx)
                if len(short_idx):
                    short_instruments = short_idx.get_level_values("instrument")
                    weights.loc[short_instruments] = -1.0 / len(short_idx)
                sub_returns = sub["ret"].copy()
                sub_returns.index = instrument_index
                gross = float((weights * sub_returns).sum()) if weights.abs().sum() > 0 else np.nan
                long_only_gross = (
                    float((long_only_weights * sub_returns).sum()) if long_only_weights.abs().sum() > 0 else np.nan
                )
                if prev_weights.empty:
                    turnover = 0.0
                else:
                    union = prev_weights.index.union(weights.index)
                    turnover = 0.5 * float(
                        (prev_weights.reindex(union, fill_value=0.0) - weights.reindex(union, fill_value=0.0))
                        .abs()
                        .sum()
                    )
                prev_weights = weights
                if prev_long_only_weights.empty:
                    long_only_turnover = 0.0
                else:
                    long_only_union = prev_long_only_weights.index.union(long_only_weights.index)
                    long_only_turnover = 0.5 * float(
                        (
                            prev_long_only_weights.reindex(long_only_union, fill_value=0.0)
                            - long_only_weights.reindex(long_only_union, fill_value=0.0)
                        )
                        .abs()
                        .sum()
                    )
                prev_long_only_weights = long_only_weights

        cost = turnover * cost_bps / 10000.0 if np.isfinite(turnover) else np.nan
        net = gross - cost if np.isfinite(gross) and np.isfinite(cost) else gross
        long_only_cost = long_only_turnover * cost_bps / 10000.0 if np.isfinite(long_only_turnover) else np.nan
        long_only_net = (
            long_only_gross - long_only_cost
            if np.isfinite(long_only_gross) and np.isfinite(long_only_cost)
            else long_only_gross
        )
        row.update(
            {
                "long_short_gross": gross,
                "turnover": turnover,
                "cost": cost,
                "long_short_net": net,
            }
        )
        long_only_row.update(
            {
                "long_only_gross": long_only_gross,
                "turnover": long_only_turnover,
                "cost": long_only_cost,
                "long_only_net": long_only_net,
            }
        )
        daily_group_returns.append(group_ret.rename(dt))
        daily_stats.append(row)
        long_only_daily_stats.append(long_only_row)

    group_returns = pd.DataFrame(daily_group_returns)
    group_returns.index.name = "datetime"
    long_short_daily = pd.DataFrame(daily_stats).set_index("datetime").sort_index()
    long_short_daily["gross_nav"] = (1.0 + long_short_daily["long_short_gross"].fillna(0.0)).cumprod()
    long_short_daily["net_nav"] = (1.0 + long_short_daily["long_short_net"].fillna(0.0)).cumprod()
    long_only_daily = pd.DataFrame(long_only_daily_stats).set_index("datetime").sort_index()
    long_only_daily["gross_nav"] = (1.0 + long_only_daily["long_only_gross"].fillna(0.0)).cumprod()
    long_only_daily["net_nav"] = (1.0 + long_only_daily["long_only_net"].fillna(0.0)).cumprod()

    grouped_returns = calc_grouped_returns(
        factor=factor,
        forward_ret=forward_returns,
        n_groups=n_groups,
        min_stocks=min_stocks,
    )
    grouped_returns.columns = group_labels
    return (
        group_returns,
        long_short_daily,
        long_only_daily,
        assign_quantile_groups(factor, n_groups=n_groups, min_stocks=min_stocks),
    )


def compute_next_open_backtest(
    factor: pd.Series,
    price_panel: pd.DataFrame,
    *,
    n_groups: int = 5,
    min_stocks: int = 10,
    long_group: int | None = None,
    short_group: int | None = None,
    cost_bps: float = 10.0,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.Series | None,
]:
    """Evaluate daily portfolios formed after close and executed next open.

    A factor observed after session ``t`` selects target weights for the open
    of ``t+1``. The non-overlapping one-session holding return is open ``t+1``
    to open ``t+2``. Ties are never broken by instrument order: a date is
    invalid unless qcut forms every requested group from distinct boundaries.
    """

    if "open" not in price_panel:
        raise ValueError("next_open_daily portfolio mode requires open prices")

    group_labels = [f"G{i}" for i in range(1, n_groups + 1)]
    long_label = f"G{long_group or n_groups}"
    short_label = f"G{short_group or 1}"
    factor_dates = pd.DatetimeIndex(
        pd.to_datetime(factor.index.get_level_values("datetime").unique())
    ).sort_values()
    open_wide = price_panel["open"].unstack("instrument").reindex(factor_dates)
    if "volume" in price_panel:
        # A zero-volume provider bar is not evidence of an executable open.
        # Preserve source OHLCV for inspection, but never create a fill from it.
        volume = price_panel["volume"].unstack("instrument").reindex_like(open_wide)
        open_wide = open_wide.where(np.isfinite(volume) & (volume > 0))
    factor_wide = factor.unstack("instrument").reindex(factor_dates)
    instruments = factor_wide.columns.union(open_wide.columns)
    open_wide = open_wide.reindex(columns=instruments)
    factor_wide = factor_wide.reindex(columns=instruments)
    # Execution requires an observed positive-volume open. Valuation may use
    # the last such price for the same, already identity-clean instrument.
    # There is deliberately no backfill, and no other input is filled.
    valuation_open = open_wide.ffill()
    observed_execution = open_wide.notna()
    row_positions = np.broadcast_to(
        np.arange(len(open_wide), dtype=float)[:, None], open_wide.shape
    )
    last_observed = pd.DataFrame(
        np.where(observed_execution, row_positions, np.nan),
        index=open_wide.index,
        columns=open_wide.columns,
    ).ffill()
    stale_age = pd.DataFrame(
        row_positions - last_observed.to_numpy(),
        index=open_wide.index,
        columns=open_wide.columns,
    )

    benchmark_open: pd.Series | None = None
    if "benchmark_open" in price_panel:
        benchmark_open = (
            price_panel["benchmark_open"]
            .groupby(level="datetime")
            .first()
            .reindex(factor_dates)
            .astype(float)
        )

    group_rows: list[pd.Series] = []
    long_short_rows: list[dict[str, Any]] = []
    long_only_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    label_parts: list[pd.Series] = []
    universe_reference: dict[pd.Timestamp, float] = {}
    benchmark_returns: dict[pd.Timestamp, float] = {}
    prev_weights = pd.Series(0.0, index=instruments, dtype=float)
    prev_long_only_weights = pd.Series(0.0, index=instruments, dtype=float)
    portfolio_state_valid = True
    has_invested = False

    for pos, signal_date in enumerate(factor_dates):
        coverage: dict[str, Any] = {
            "signal_date": signal_date,
            "execution_date": pd.NaT,
            "exit_date": pd.NaT,
            "valid_stock_count": 0,
            "valid_return_count": 0,
            "distinct_factor_count": 0,
            "formed_groups": 0,
            "valid_grouping": False,
            "valid_portfolio_return": False,
            "pre_investment_period": False,
            "stale_valuation_instrument_count": 0,
            "max_stale_valuation_sessions": 0,
            "frozen_exposure": 0.0,
            "long_only_frozen_exposure": 0.0,
            "unresolved_position_instruments": "",
            "terminal_position_count": 0,
            "terminal_unresolved_position_instruments": "",
            "terminal_frozen_exposure": 0.0,
            "portfolio_state_valid_before": portfolio_state_valid,
            "portfolio_state_valid_after": portfolio_state_valid,
            "portfolio_failure_reason": "",
            "portfolio_failure_instruments": "",
        }
        coverage.update({f"{label}_size": 0 for label in group_labels})
        if pos + 2 >= len(factor_dates):
            coverage["portfolio_failure_reason"] = "no_complete_holding_window"
            coverage_rows.append(coverage)
            continue

        execution_date = factor_dates[pos + 1]
        exit_date = factor_dates[pos + 2]
        coverage["execution_date"] = execution_date
        coverage["exit_date"] = exit_date
        entry_open = open_wide.loc[execution_date]
        entry_value = valuation_open.loc[execution_date]
        exit_value = valuation_open.loc[exit_date]
        entry_stale_age = stale_age.loc[execution_date]
        exit_stale_age = stale_age.loc[exit_date]
        signal = factor_wide.loc[signal_date].replace([np.inf, -np.inf], np.nan)
        executable = signal.notna() & entry_open.notna() & np.isfinite(entry_open) & (entry_open > 0)
        eligible_factor = signal.loc[executable]
        coverage["valid_stock_count"] = int(len(eligible_factor))
        coverage["distinct_factor_count"] = int(eligible_factor.nunique(dropna=True))
        valuation_returns = exit_value.divide(entry_value).subtract(1.0)
        eligible_returns = valuation_returns.reindex(eligible_factor.index)
        coverage["valid_return_count"] = int(
            (eligible_returns.notna() & np.isfinite(eligible_returns)).sum()
        )

        group_ids: pd.Series | None = None
        if (
            len(eligible_factor) >= max(min_stocks, n_groups)
            and eligible_factor.nunique(dropna=True) >= n_groups
        ):
            try:
                codes = pd.qcut(eligible_factor, q=n_groups, labels=False, duplicates="drop")
            except ValueError:
                codes = None
            if codes is not None and int(codes.nunique(dropna=True)) == n_groups:
                if set(int(value) for value in codes.dropna().unique()) == set(range(n_groups)):
                    group_ids = codes.map(lambda value: f"G{int(value) + 1}")

        group_ret = pd.Series(np.nan, index=group_labels, dtype=float)
        gross = turnover = cost = net = np.nan
        long_only_gross = long_only_turnover = long_only_cost = long_only_net = np.nan
        long_members = pd.Index([], dtype=object)
        short_members = pd.Index([], dtype=object)
        if group_ids is not None:
            coverage["formed_groups"] = int(group_ids.nunique())
            coverage["valid_grouping"] = True
            for label in group_labels:
                members = group_ids.index[group_ids == label]
                coverage[f"{label}_size"] = int(len(members))
                member_returns = valuation_returns.reindex(members)
                if len(members) and member_returns.notna().all() and np.isfinite(member_returns).all():
                    group_ret.loc[label] = float(member_returns.mean())
            label_index = pd.MultiIndex.from_arrays(
                [[signal_date] * len(group_ids), group_ids.index],
                names=["datetime", "instrument"],
            )
            label_parts.append(pd.Series(group_ids.to_numpy(), index=label_index, name="group"))
            long_members = group_ids.index[group_ids == long_label]
            short_members = group_ids.index[group_ids == short_label]
            if eligible_returns.notna().all() and np.isfinite(eligible_returns).all():
                universe_reference[execution_date] = float(eligible_returns.mean())

        execution_available = entry_open.notna() & np.isfinite(entry_open) & (entry_open > 0)

        def _target_with_frozen(
            previous: pd.Series,
            longs: pd.Index,
            shorts: pd.Index,
        ) -> tuple[pd.Series, pd.Series]:
            held = previous.ne(0.0)
            frozen = held & ~execution_available
            target = previous.where(frozen, 0.0)
            frozen_weights = target.copy()
            long_budget = max(1.0 - float(target.clip(lower=0.0).sum()), 0.0)
            short_budget = max(1.0 - float((-target.clip(upper=0.0)).sum()), 0.0)
            if len(longs):
                target.loc[longs] = long_budget / len(longs)
            if len(shorts):
                target.loc[shorts] = -short_budget / len(shorts)
            return target, frozen_weights

        target_weights, frozen_weights = _target_with_frozen(
            prev_weights, long_members, short_members
        )
        target_long_only, frozen_long_only = _target_with_frozen(
            prev_long_only_weights, long_members, pd.Index([], dtype=object)
        )
        coverage["frozen_exposure"] = float(frozen_weights.abs().sum())
        coverage["long_only_frozen_exposure"] = float(frozen_long_only.abs().sum())
        held_target = target_weights.ne(0.0) | target_long_only.ne(0.0)
        held_names = held_target.index[held_target]
        unresolved = held_names[
            entry_value.reindex(held_names).isna()
            | exit_value.reindex(held_names).isna()
            | ~np.isfinite(entry_value.reindex(held_names))
            | ~np.isfinite(exit_value.reindex(held_names))
            | (entry_value.reindex(held_names) <= 0)
        ]
        stale_names = held_names[
            (entry_stale_age.reindex(held_names).fillna(0.0) > 0)
            | (exit_stale_age.reindex(held_names).fillna(0.0) > 0)
        ]
        coverage["stale_valuation_instrument_count"] = int(len(stale_names))
        if len(stale_names):
            coverage["max_stale_valuation_sessions"] = int(
                max(
                    entry_stale_age.reindex(stale_names).max(skipna=True),
                    exit_stale_age.reindex(stale_names).max(skipna=True),
                )
            )
        coverage["unresolved_position_instruments"] = ",".join(map(str, unresolved))

        if not portfolio_state_valid:
            coverage["portfolio_failure_reason"] = "portfolio_state_previously_invalid"
        elif len(unresolved):
            coverage["portfolio_failure_reason"] = "unresolved_valuation_position"
            coverage["portfolio_failure_instruments"] = ",".join(map(str, unresolved))
            portfolio_state_valid = False
        elif not has_invested and group_ids is None:
            coverage["pre_investment_period"] = True
            coverage["portfolio_failure_reason"] = "pre_investment_warmup"
        else:
            if group_ids is not None and (target_weights.ne(0.0).any() or target_long_only.ne(0.0).any()):
                has_invested = True
            ls_returns = valuation_returns.reindex(instruments).fillna(0.0)
            gross = float((target_weights * ls_returns).sum())
            long_only_gross = float((target_long_only * ls_returns).sum())
            # Frozen instruments have zero target delta. Costs therefore apply
            # only to trades that can actually execute at this session's open.
            turnover = 0.5 * float((target_weights - prev_weights).abs().sum())
            long_only_turnover = 0.5 * float(
                (target_long_only - prev_long_only_weights).abs().sum()
            )
            cost = turnover * cost_bps / 10000.0
            long_only_cost = long_only_turnover * cost_bps / 10000.0
            net = gross - cost
            long_only_net = long_only_gross - long_only_cost
            ls_denominator = 1.0 + gross
            lo_denominator = 1.0 + long_only_gross
            if (
                not np.isfinite(ls_denominator)
                or not np.isfinite(lo_denominator)
                or ls_denominator <= 0.0
                or lo_denominator <= 0.0
            ):
                gross = turnover = cost = net = np.nan
                long_only_gross = long_only_turnover = long_only_cost = long_only_net = np.nan
                coverage["portfolio_failure_reason"] = "unresolved_nonpositive_portfolio_value"
                portfolio_state_valid = False
            else:
                prev_weights = target_weights.mul(1.0 + ls_returns) / ls_denominator
                prev_long_only_weights = target_long_only.mul(1.0 + ls_returns) / lo_denominator
                coverage["valid_portfolio_return"] = True

        if benchmark_open is not None:
            benchmark_entry = benchmark_open.loc[execution_date]
            benchmark_exit = benchmark_open.loc[exit_date]
            if (
                np.isfinite(benchmark_entry)
                and np.isfinite(benchmark_exit)
                and benchmark_entry > 0
            ):
                benchmark_returns[execution_date] = float(benchmark_exit / benchmark_entry - 1.0)

        group_rows.append(group_ret.rename(execution_date))
        long_short_rows.append(
            {
                "datetime": execution_date,
                "signal_date": signal_date,
                "exit_date": exit_date,
                "long_short_gross": gross,
                "turnover": turnover,
                "cost": cost,
                "long_short_net": net,
            }
        )
        long_only_rows.append(
            {
                "datetime": execution_date,
                "signal_date": signal_date,
                "exit_date": exit_date,
                "long_only_gross": long_only_gross,
                "turnover": long_only_turnover,
                "cost": long_only_cost,
                "long_only_net": long_only_net,
            }
        )
        coverage["portfolio_state_valid_after"] = portfolio_state_valid
        coverage_rows.append(coverage)

    terminal_positions = prev_weights.index[
        prev_weights.ne(0.0) | prev_long_only_weights.ne(0.0)
    ]
    terminal_execution = open_wide.iloc[-1].reindex(terminal_positions)
    terminal_unresolved = terminal_execution.index[
        terminal_execution.isna() | ~np.isfinite(terminal_execution) | (terminal_execution <= 0)
    ]
    terminal_frozen_exposure = float(
        prev_weights.reindex(terminal_unresolved).abs().sum()
    )
    for record in reversed(coverage_rows):
        if pd.notna(record["exit_date"]):
            record["terminal_position_count"] = int(len(terminal_positions))
            record["terminal_unresolved_position_instruments"] = ",".join(
                map(str, terminal_unresolved)
            )
            record["terminal_frozen_exposure"] = terminal_frozen_exposure
            break

    group_returns = pd.DataFrame(group_rows, columns=group_labels)
    group_returns.index.name = "datetime"
    long_short_daily = pd.DataFrame(long_short_rows).set_index("datetime")
    long_only_daily = pd.DataFrame(long_only_rows).set_index("datetime")
    for frame, gross_col, net_col in (
        (long_short_daily, "long_short_gross", "long_short_net"),
        (long_only_daily, "long_only_gross", "long_only_net"),
    ):
        frame["gross_nav"] = (1.0 + frame[gross_col]).cumprod()
        frame["net_nav"] = (1.0 + frame[net_col]).cumprod()

    if label_parts:
        group_assignments = pd.concat(label_parts).sort_index()
    else:
        empty_index = pd.MultiIndex.from_arrays([[], []], names=["datetime", "instrument"])
        group_assignments = pd.Series(dtype=object, index=empty_index, name="group")
    coverage_frame = pd.DataFrame(coverage_rows).set_index("signal_date")
    coverage_frame.index.name = "datetime"
    universe_series = pd.Series(universe_reference, name="universe_reference_return").sort_index()
    benchmark_series = (
        pd.Series(benchmark_returns, name="benchmark_return").sort_index()
        if benchmark_open is not None
        else None
    )
    return (
        group_returns,
        long_short_daily,
        long_only_daily,
        group_assignments,
        coverage_frame,
        universe_series,
        benchmark_series,
    )


def summarize_quantile_coverage(coverage: pd.DataFrame) -> dict[str, Any]:
    holding_window = coverage["execution_date"].notna() & coverage["exit_date"].notna()
    eligible = coverage.loc[holding_window]
    valid = eligible["valid_grouping"].astype(bool) if len(eligible) else pd.Series(dtype=bool)
    group_size_cols = [col for col in coverage.columns if col.startswith("G") and col.endswith("_size")]
    valid_sizes = eligible.loc[valid, group_size_cols].replace(0, np.nan) if len(eligible) else pd.DataFrame()
    pre_investment = (
        eligible["pre_investment_period"].astype(bool)
        if len(eligible) and "pre_investment_period" in eligible
        else pd.Series(False, index=eligible.index, dtype=bool)
    )
    expected_portfolio = ~pre_investment
    valid_portfolio = eligible["valid_portfolio_return"].astype(bool) if len(eligible) else pd.Series(dtype=bool)
    valid_portfolio_dates = eligible.index[valid_portfolio] if len(eligible) else pd.DatetimeIndex([])
    reasons = eligible["portfolio_failure_reason"].fillna("").astype(str) if len(eligible) else pd.Series(dtype=str)
    missing_price_failures = reasons.str.startswith("missing_") if len(reasons) else pd.Series(dtype=bool)
    invalidations = (
        eligible["portfolio_state_valid_before"].astype(bool)
        & ~eligible["portfolio_state_valid_after"].astype(bool)
        if len(eligible)
        else pd.Series(dtype=bool)
    )
    invalidation_dates = eligible.index[invalidations] if len(eligible) else pd.DatetimeIndex([])
    first_invalidation = eligible.loc[invalidations].iloc[0] if len(invalidation_dates) else None
    stale_dates = (
        expected_portfolio & eligible["stale_valuation_instrument_count"].gt(0)
        if len(eligible) and "stale_valuation_instrument_count" in eligible
        else pd.Series(False, index=eligible.index, dtype=bool)
    )
    unresolved_values = (
        eligible["unresolved_position_instruments"].fillna("").astype(str)
        if len(eligible) and "unresolved_position_instruments" in eligible
        else pd.Series(dtype=str)
    )
    unresolved_names = sorted(
        {name for value in unresolved_values for name in value.split(",") if name}
    )
    expected_count = int(expected_portfolio.sum()) if len(expected_portfolio) else 0
    return {
        "evaluation_dates": float(len(coverage)),
        "holding_window_dates": float(len(eligible)),
        "pre_investment_dates": float(pre_investment.sum()) if len(pre_investment) else 0.0,
        "expected_portfolio_return_dates": float(expected_count),
        "valid_grouping_dates": float(valid.sum()) if len(valid) else 0.0,
        "valid_grouping_fraction": float(valid.mean()) if len(valid) else float("nan"),
        "median_valid_stock_count": float(eligible["valid_stock_count"].median()) if len(eligible) else float("nan"),
        "min_valid_stock_count": float(eligible["valid_stock_count"].min()) if len(eligible) else float("nan"),
        "median_valid_return_count": float(eligible["valid_return_count"].median()) if len(eligible) else float("nan"),
        "median_distinct_factor_count": float(eligible["distinct_factor_count"].median())
        if len(eligible)
        else float("nan"),
        "median_formed_groups": float(eligible["formed_groups"].median()) if len(eligible) else float("nan"),
        "min_formed_group_size": float(valid_sizes.min(axis=1).min()) if not valid_sizes.empty else float("nan"),
        "max_formed_group_size": float(valid_sizes.max(axis=1).max()) if not valid_sizes.empty else float("nan"),
        "valid_portfolio_return_dates": float(valid_portfolio.sum()) if len(valid_portfolio) else 0.0,
        "valid_portfolio_return_fraction": (
            float(valid_portfolio[expected_portfolio].mean()) if expected_count else float("nan")
        ),
        "holding_window_return_fraction": float(valid_portfolio.mean()) if len(valid_portfolio) else float("nan"),
        "first_valid_portfolio_date": (
            str(pd.Timestamp(valid_portfolio_dates.min()).date()) if len(valid_portfolio_dates) else ""
        ),
        "last_valid_portfolio_date": (
            str(pd.Timestamp(valid_portfolio_dates.max()).date()) if len(valid_portfolio_dates) else ""
        ),
        "first_valid_execution_date": (
            str(pd.Timestamp(eligible.loc[valid_portfolio, "execution_date"].iloc[0]).date())
            if len(valid_portfolio_dates) else ""
        ),
        "last_valid_exit_date": (
            str(pd.Timestamp(eligible.loc[valid_portfolio, "exit_date"].iloc[-1]).date())
            if len(valid_portfolio_dates) else ""
        ),
        "missing_price_failure_dates": float(missing_price_failures.sum()) if len(missing_price_failures) else 0.0,
        "stale_valuation_dates": float(stale_dates.sum()) if len(stale_dates) else 0.0,
        "stale_valuation_frequency": (
            float(stale_dates.sum() / expected_count) if expected_count else float("nan")
        ),
        "max_stale_valuation_sessions": (
            float(eligible["max_stale_valuation_sessions"].max())
            if len(eligible) and "max_stale_valuation_sessions" in eligible
            else 0.0
        ),
        "mean_frozen_exposure": (
            float(eligible.loc[expected_portfolio, "frozen_exposure"].mean())
            if expected_count and "frozen_exposure" in eligible else float("nan")
        ),
        "max_frozen_exposure": (
            float(eligible.loc[expected_portfolio, "frozen_exposure"].max())
            if expected_count and "frozen_exposure" in eligible else float("nan")
        ),
        "unresolved_position_dates": float(unresolved_values.ne("").sum()) if len(unresolved_values) else 0.0,
        "unresolved_position_instruments": ",".join(unresolved_names),
        "terminal_position_count": (
            float(eligible["terminal_position_count"].max())
            if len(eligible) and "terminal_position_count" in eligible else 0.0
        ),
        "terminal_unresolved_position_instruments": (
            str(eligible["terminal_unresolved_position_instruments"].iloc[-1])
            if len(eligible) and "terminal_unresolved_position_instruments" in eligible else ""
        ),
        "terminal_frozen_exposure": (
            float(eligible["terminal_frozen_exposure"].max())
            if len(eligible) and "terminal_frozen_exposure" in eligible else 0.0
        ),
        "portfolio_state_invalidated": bool(len(invalidation_dates)),
        "portfolio_state_invalidation_date": (
            str(pd.Timestamp(invalidation_dates.min()).date()) if len(invalidation_dates) else ""
        ),
        "portfolio_state_invalidation_execution_date": (
            str(pd.Timestamp(first_invalidation["execution_date"]).date())
            if first_invalidation is not None
            else ""
        ),
        "portfolio_state_invalidation_exit_date": (
            str(pd.Timestamp(first_invalidation["exit_date"]).date())
            if first_invalidation is not None
            else ""
        ),
        "portfolio_state_invalidation_instruments": (
            str(first_invalidation["portfolio_failure_instruments"])
            if first_invalidation is not None
            else ""
        ),
        "portfolio_state_invalidation_reason": (
            str(first_invalidation["portfolio_failure_reason"]) if first_invalidation is not None else ""
        ),
    }


def summarize_group_backtest(
    group_returns: pd.DataFrame,
    long_short_daily: pd.DataFrame,
    long_only_daily: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    def _positive_rate(series: pd.Series) -> float:
        clean = series.dropna()
        return float((clean > 0).mean()) if len(clean) else float("nan")

    def _period_positive_rate(series: pd.Series, freq: str) -> float:
        clean = series.dropna()
        if clean.empty:
            return float("nan")
        grouped = clean.groupby(clean.index.to_period(freq)).mean()
        return float((grouped > 0).mean()) if len(grouped) else float("nan")

    group_nav = (1.0 + group_returns.fillna(0.0)).cumprod()
    group_mean = group_returns.mean()
    valid_group_mean = group_mean.dropna()
    best_group = str(valid_group_mean.idxmax()) if len(valid_group_mean) else ""
    worst_group = str(valid_group_mean.idxmin()) if len(valid_group_mean) else ""

    benchmark_series = None
    if benchmark_returns is not None:
        benchmark_series = benchmark_returns.reindex(long_short_daily.index).astype(float)
        benchmark_series = benchmark_series.replace([np.inf, -np.inf], np.nan).rename("benchmark_return")
        long_short_daily["benchmark_return"] = benchmark_series
        long_short_daily["gross_excess"] = long_short_daily["long_short_gross"] - benchmark_series
        long_short_daily["net_excess"] = long_short_daily["long_short_net"] - benchmark_series
        long_only_daily["benchmark_return"] = benchmark_series
        long_only_daily["gross_excess"] = long_only_daily["long_only_gross"] - benchmark_series
        long_only_daily["net_excess"] = long_only_daily["long_only_net"] - benchmark_series

    gross = summarize_return_series(long_short_daily["long_short_gross"])
    net = summarize_return_series(long_short_daily["long_short_net"])
    long_only_gross = summarize_return_series(long_only_daily["long_only_gross"])
    long_only_net = summarize_return_series(long_only_daily["long_only_net"])
    benchmark = summarize_return_series(benchmark_series) if benchmark_series is not None else {}
    gross_excess = summarize_return_series(long_short_daily["gross_excess"]) if "gross_excess" in long_short_daily else {}
    net_excess = summarize_return_series(long_short_daily["net_excess"]) if "net_excess" in long_short_daily else {}
    long_only_gross_excess = (
        summarize_return_series(long_only_daily["gross_excess"]) if "gross_excess" in long_only_daily else {}
    )
    long_only_net_excess = summarize_return_series(long_only_daily["net_excess"]) if "net_excess" in long_only_daily else {}
    long_group = str(group_returns.columns[-1]) if len(group_returns.columns) else ""
    summary = {
        "top_group_mean_return": float(group_mean.max()) if len(group_mean) else float("nan"),
        "bottom_group_mean_return": float(group_mean.min()) if len(group_mean) else float("nan"),
        "best_group": best_group,
        "worst_group": worst_group,
        "long_only_group": long_group,
        "long_only_win_rate": _positive_rate(long_only_daily["long_only_net"]),
        "long_only_monthly_win_rate": _period_positive_rate(long_only_daily["long_only_net"], "M"),
        "long_only_yearly_win_rate": _period_positive_rate(long_only_daily["long_only_net"], "Y"),
        "long_only_mean_turnover": float(long_only_daily["turnover"].dropna().mean())
        if long_only_daily["turnover"].notna().any()
        else float("nan"),
        "long_only_mean_cost_bps": float(long_only_daily["cost"].dropna().mean() * 10000.0)
        if long_only_daily["cost"].notna().any()
        else float("nan"),
        "long_only_gross_ann_return": long_only_gross["ann_return"],
        "long_only_gross_sharpe": long_only_gross["sharpe"],
        "long_only_gross_max_drawdown": long_only_gross["max_drawdown"],
        "long_only_net_ann_return": long_only_net["ann_return"],
        "long_only_net_sharpe": long_only_net["sharpe"],
        "long_only_net_max_drawdown": long_only_net["max_drawdown"],
        "gross_win_rate": _positive_rate(long_short_daily["long_short_gross"]),
        "net_win_rate": _positive_rate(long_short_daily["long_short_net"]),
        "net_monthly_win_rate": _period_positive_rate(long_short_daily["long_short_net"], "M"),
        "net_yearly_win_rate": _period_positive_rate(long_short_daily["long_short_net"], "Y"),
        "mean_turnover": float(long_short_daily["turnover"].dropna().mean())
        if long_short_daily["turnover"].notna().any()
        else float("nan"),
        "mean_cost_bps": float(long_short_daily["cost"].dropna().mean() * 10000.0)
        if long_short_daily["cost"].notna().any()
        else float("nan"),
        "gross_ann_return": gross["ann_return"],
        "gross_sharpe": gross["sharpe"],
        "gross_max_drawdown": gross["max_drawdown"],
        "net_ann_return": net["ann_return"],
        "net_sharpe": net["sharpe"],
        "net_max_drawdown": net["max_drawdown"],
        "benchmark_ann_return": benchmark.get("ann_return", float("nan")),
        "benchmark_mean_daily_return": benchmark.get("mean_daily_return", float("nan")),
        "long_only_gross_excess_ann_return": long_only_gross_excess.get("ann_return", float("nan")),
        "long_only_net_excess_ann_return": long_only_net_excess.get("ann_return", float("nan")),
        "long_only_gross_excess_mean_daily_return": long_only_gross_excess.get("mean_daily_return", float("nan")),
        "long_only_net_excess_mean_daily_return": long_only_net_excess.get("mean_daily_return", float("nan")),
        "gross_excess_ann_return": gross_excess.get("ann_return", float("nan")),
        "net_excess_ann_return": net_excess.get("ann_return", float("nan")),
        "gross_excess_mean_daily_return": gross_excess.get("mean_daily_return", float("nan")),
        "net_excess_mean_daily_return": net_excess.get("mean_daily_return", float("nan")),
    }
    return summary, group_nav


def run_alphalens_analysis(
    factor: pd.Series,
    price_panel: pd.DataFrame,
    periods: Sequence[int] = (1, 5, 10),
    quantiles: int = 5,
    max_loss: float = 0.35,
    make_tearsheet: bool = False,
) -> dict[str, Any]:
    try:
        import alphalens.utils as alphalens_utils
        from alphalens.performance import factor_information_coefficient
        from alphalens.tears import create_full_tear_sheet
        from alphalens.utils import get_clean_factor_and_forward_returns
    except Exception as exc:
        return {"status": "skipped", "reason": f"alphalens not available: {exc}"}

    class _LegacyModeResult:
        def __init__(self, value: float, count: int = 1) -> None:
            self.mode = np.array([value])
            self.count = np.array([count])

    def _legacy_mode_compatible(
        values: Sequence[int | float],
        axis: int | None = None,
        nan_policy: str = "propagate",
        keepdims: bool = False,
    ) -> _LegacyModeResult:
        del axis, nan_policy, keepdims
        arr = np.asarray(list(values))
        if arr.size == 0:
            return _LegacyModeResult(0)
        mode_values = pd.Series(arr).mode(dropna=False)
        if mode_values.empty:
            return _LegacyModeResult(arr[0], count=1)
        mode_value = mode_values.iloc[0]
        count = int((pd.Series(arr) == mode_value).sum())
        return _LegacyModeResult(mode_value, count=count)

    def _quantize_factor_compatible(
        factor_data: pd.DataFrame,
        quantiles: int | Sequence[float] | None = 5,
        bins: int | Sequence[float] | None = None,
        by_group: bool = False,
        no_raise: bool = False,
        zero_aware: bool = False,
    ) -> pd.Series:
        if not ((quantiles is not None and bins is None) or (quantiles is None and bins is not None)):
            raise ValueError("Either quantiles or bins should be provided")
        if zero_aware and not (isinstance(quantiles, int) or isinstance(bins, int)):
            raise ValueError("zero_aware should only be True when quantiles or bins is an integer")

        def quantile_calc(x, _quantiles, _bins, _zero_aware, _no_raise):
            try:
                if _quantiles is not None and _bins is None and not _zero_aware:
                    return pd.qcut(x, _quantiles, labels=False, duplicates="drop") + 1
                if _quantiles is not None and _bins is None and _zero_aware:
                    pos_quantiles = pd.qcut(
                        x[x >= 0], _quantiles // 2, labels=False, duplicates="drop"
                    ) + _quantiles // 2 + 1
                    neg_quantiles = pd.qcut(
                        x[x < 0], _quantiles // 2, labels=False, duplicates="drop"
                    ) + 1
                    return pd.concat([pos_quantiles, neg_quantiles]).sort_index()
                if _bins is not None and _quantiles is None and not _zero_aware:
                    return pd.cut(x, _bins, labels=False) + 1
                if _bins is not None and _quantiles is None and _zero_aware:
                    pos_bins = pd.cut(x[x >= 0], _bins // 2, labels=False) + _bins // 2 + 1
                    neg_bins = pd.cut(x[x < 0], _bins // 2, labels=False) + 1
                    return pd.concat([pos_bins, neg_bins]).sort_index()
            except Exception:
                if _no_raise:
                    return pd.Series(index=x.index, dtype=float)
                raise
            return pd.Series(index=x.index, dtype=float)

        grouper = [factor_data.index.get_level_values("date")]
        if by_group:
            grouper.append("group")

        factor_quantile = (
            factor_data.groupby(grouper, group_keys=False)["factor"]
            .apply(quantile_calc, quantiles, bins, zero_aware, no_raise)
            .dropna()
        )
        if isinstance(factor_quantile.index, pd.MultiIndex) and factor_quantile.index.nlevels > 2:
            factor_quantile.index = factor_quantile.index.droplevel(list(range(factor_quantile.index.nlevels - 2)))
        factor_quantile.name = "factor_quantile"
        return factor_quantile

    alphalens_utils.mode = _legacy_mode_compatible
    alphalens_utils.quantize_factor = _quantize_factor_compatible

    idx = factor.index.intersection(price_panel.index)
    factor = factor.reindex(idx).replace([np.inf, -np.inf], np.nan)
    close_s = price_panel.reindex(idx)["close"].astype(float).replace([np.inf, -np.inf], np.nan)
    prices_wide = close_s.unstack(level=1).sort_index()

    factor_al = factor.copy()
    factor_al.index = factor_al.index.set_names(["date", "asset"])
    prices_wide.index.name = "date"
    prices_wide.columns.name = "asset"

    clean_factor_data = get_clean_factor_and_forward_returns(
        factor=factor_al,
        prices=prices_wide,
        periods=list(periods),
        quantiles=quantiles,
        max_loss=max_loss,
    )
    ic_frame = factor_information_coefficient(clean_factor_data)
    metrics = {
        "status": "ok",
        "periods": list(periods),
        "quantiles": int(quantiles),
        "max_loss": float(max_loss),
        "n_rows_clean_factor": int(clean_factor_data.shape[0]),
        "ic_mean": {},
        "ic_ir": {},
    }
    for col in ic_frame.columns:
        mu = float(ic_frame[col].mean())
        sd = float(ic_frame[col].std(ddof=1))
        metrics["ic_mean"][str(col)] = mu
        metrics["ic_ir"][str(col)] = float(mu / sd) if np.isfinite(sd) and sd > 1e-12 else float("nan")
    if make_tearsheet:
        create_full_tear_sheet(clean_factor_data)
    return {
        "metrics": metrics,
        "tables": {
            "alphalens_ic": ic_frame,
            "alphalens_clean_factor": clean_factor_data,
        },
    }


def run_single_factor_backtest(
    *,
    factor: pd.Series,
    label: pd.Series,
    exposures: pd.DataFrame,
    price_panel: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
    config: BacktestConfig | None = None,
) -> dict[str, Any]:
    cfg = config or BacktestConfig()
    meta = dict(metadata or {})

    idx = factor.index.intersection(label.index)
    factor = factor.reindex(idx).replace([np.inf, -np.inf], np.nan)
    label = label.reindex(idx).replace([np.inf, -np.inf], np.nan)
    exposures = exposures.reindex(idx)
    price_panel = price_panel.reindex(idx)

    if cfg.winsorize:
        factor = winsorize_mad(factor)
    if cfg.zscore:
        factor = zscore_cs(factor)

    valid_per_day = factor.groupby(level=0).count()
    coverage_metrics = {
        "n_rows": float(len(factor)),
        "valid_ratio": float(factor.notna().mean()),
        "median_daily_valid_count": float(valid_per_day.median()) if len(valid_per_day) else float("nan"),
        "min_daily_valid_count": float(valid_per_day.min()) if len(valid_per_day) else float("nan"),
        "max_daily_valid_count": float(valid_per_day.max()) if len(valid_per_day) else float("nan"),
    }

    quick_ic_series = calc_ic(factor, label, min_stocks=cfg.min_stocks)
    quick_metrics, monthly_quick, yearly_quick, rolling_quick = summarize_ic_profile(
        quick_ic_series, rolling_window=cfg.rolling_window
    )
    quick_rank_ic_series = calc_rank_ic(factor, label, min_stocks=cfg.min_stocks)
    quick_rank_metrics, monthly_quick_rank, yearly_quick_rank, rolling_quick_rank = summarize_ic_profile(
        quick_rank_ic_series, rolling_window=cfg.rolling_window
    )

    tables: dict[str, pd.Series | pd.DataFrame] = {
        "factor": factor,
        "quick_ic_series": quick_ic_series.to_frame("ic"),
        "quick_ic_monthly": monthly_quick,
        "quick_ic_yearly": yearly_quick,
        "quick_ic_rolling": rolling_quick,
        "quick_rank_ic_series": quick_rank_ic_series.to_frame("rank_ic"),
        "quick_rank_ic_monthly": monthly_quick_rank,
        "quick_rank_ic_yearly": yearly_quick_rank,
        "quick_rank_ic_rolling": rolling_quick_rank,
    }
    metrics: dict[str, Any] = {
        **meta,
        "coverage": coverage_metrics,
        "quick_ic": quick_metrics,
        "quick_rank_ic": quick_rank_metrics,
    }

    if cfg.pure_mode != "none":
        bases = exposures.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
        bases = bases.dropna(axis=1, how="all")
        if bases.shape[1] == 0:
            raise ValueError("pure ic requested but no numeric exposures are available")
        factor_resid = gram_schmidt_orthogonalize(factor, bases, min_stocks=cfg.min_stocks)
        if cfg.pure_mode == "partial":
            label_resid = gram_schmidt_orthogonalize(label, bases, min_stocks=cfg.min_stocks)
            pure_ic_series = calc_ic(factor_resid, label_resid, min_stocks=cfg.min_stocks)
            pure_rank_ic_series = calc_rank_ic(factor_resid, label_resid, min_stocks=cfg.min_stocks)
        else:
            pure_ic_series = calc_ic(factor_resid, label, min_stocks=cfg.min_stocks)
            pure_rank_ic_series = calc_rank_ic(factor_resid, label, min_stocks=cfg.min_stocks)
        pure_metrics, monthly_pure, yearly_pure, rolling_pure = summarize_ic_profile(
            pure_ic_series, rolling_window=cfg.rolling_window
        )
        pure_rank_metrics, monthly_pure_rank, yearly_pure_rank, rolling_pure_rank = summarize_ic_profile(
            pure_rank_ic_series, rolling_window=cfg.rolling_window
        )
        pure_metrics["mode"] = cfg.pure_mode
        pure_metrics["n_bases"] = int(bases.shape[1])
        metrics["pure_ic"] = pure_metrics
        pure_rank_metrics["mode"] = cfg.pure_mode
        pure_rank_metrics["n_bases"] = int(bases.shape[1])
        metrics["pure_rank_ic"] = pure_rank_metrics
        tables.update(
            {
                "pure_ic_series": pure_ic_series.to_frame("pure_ic"),
                "pure_ic_monthly": monthly_pure,
                "pure_ic_yearly": yearly_pure,
                "pure_ic_rolling": rolling_pure,
                "pure_rank_ic_series": pure_rank_ic_series.to_frame("pure_rank_ic"),
                "pure_rank_ic_monthly": monthly_pure_rank,
                "pure_rank_ic_yearly": yearly_pure_rank,
                "pure_rank_ic_rolling": rolling_pure_rank,
            }
        )

    legacy_group_returns, legacy_long_short, legacy_long_only, legacy_group_labels = compute_long_short_backtest(
        factor=factor,
        forward_returns=label,
        n_groups=cfg.n_groups,
        min_stocks=cfg.min_stocks,
        long_group=cfg.long_group,
        short_group=cfg.short_group,
        cost_bps=cfg.cost_bps,
    )
    legacy_reference = label.groupby(level=0).mean().rename("benchmark_return")
    legacy_metrics, legacy_group_nav = summarize_group_backtest(
        legacy_group_returns,
        legacy_long_short,
        legacy_long_only,
        benchmark_returns=legacy_reference,
    )
    legacy_metrics.update(
        {
            "portfolio_mode": "legacy_forward_label",
            "portfolio_return_horizon_sessions": float(meta.get("label_horizon", np.nan)),
            "execution_timing": "same_signal_date_diagnostic",
            "benchmark_source": "equal_weight_universe_forward_label",
            "is_executable": False,
        }
    )

    if cfg.portfolio_mode == "legacy_forward_label":
        metrics["group_backtest"] = legacy_metrics
        tables.update(
            {
                "group_returns": legacy_group_returns,
                "group_nav": legacy_group_nav,
                "long_short_daily": legacy_long_short,
                "long_only_daily": legacy_long_only,
                "group_labels": legacy_group_labels.to_frame("group"),
            }
        )
    elif cfg.portfolio_mode == "next_open_daily":
        (
            group_returns,
            long_short_daily,
            long_only_daily,
            group_labels,
            quantile_coverage,
            universe_reference,
            benchmark_returns,
        ) = compute_next_open_backtest(
            factor,
            price_panel,
            n_groups=cfg.n_groups,
            min_stocks=cfg.min_stocks,
            long_group=cfg.long_group,
            short_group=cfg.short_group,
            cost_bps=cfg.cost_bps,
        )
        group_metrics, group_nav = summarize_group_backtest(
            group_returns,
            long_short_daily,
            long_only_daily,
            benchmark_returns=benchmark_returns,
        )
        performance_keys = tuple(group_metrics)
        group_nav = (1.0 + group_returns).cumprod()
        coverage_summary = summarize_quantile_coverage(quantile_coverage)
        universe_summary = summarize_return_series(universe_reference)
        group_metrics.update(
            {
                "portfolio_mode": "next_open_daily",
                "portfolio_return_horizon_sessions": 1.0,
                "execution_timing": "signal_t_close_entry_t_plus_1_open_exit_t_plus_2_open",
                "benchmark_source": (
                    "external_benchmark_open" if benchmark_returns is not None else "unavailable"
                ),
                "long_short_reference": "cash_zero_return",
                "universe_reference_source": "equal_weight_executable_universe_next_open",
                "universe_reference_ann_return": universe_summary["ann_return"],
                "universe_reference_mean_daily_return": universe_summary["mean_daily_return"],
                "is_executable": False,
                "performance_interpretation": "simplified_research_mark_to_market_estimate",
                "valuation_policy": "last_valid_traded_open_within_identity_clean_history",
                **{f"quantile_{key}": value for key, value in coverage_summary.items()},
            }
        )
        # A dollar-neutral long-short portfolio is compared with zero-return
        # cash. An external equity benchmark, when present, applies to the
        # long-only portfolio and benchmark fields on the same open-to-open day.
        group_metrics["gross_excess_ann_return"] = group_metrics["gross_ann_return"]
        group_metrics["net_excess_ann_return"] = group_metrics["net_ann_return"]
        long_short_daily["gross_excess"] = long_short_daily["long_short_gross"]
        long_short_daily["net_excess"] = long_short_daily["long_short_net"]
        group_metrics["gross_excess_mean_daily_return"] = float(
            long_short_daily["long_short_gross"].dropna().mean()
        )
        group_metrics["net_excess_mean_daily_return"] = float(
            long_short_daily["long_short_net"].dropna().mean()
        )
        group_metrics["benchmark_valid_dates"] = float(
            benchmark_returns.notna().sum()
        ) if benchmark_returns is not None else 0.0
        # Canonical metrics feed decisions, archive, prompts and memory. A
        # dropna summary of a truncated NAV is only a partial-period diagnostic.
        complete = (coverage_summary["expected_portfolio_return_dates"] > 0
                    and coverage_summary["valid_portfolio_return_fraction"] == 1.0
                    and not coverage_summary["portfolio_state_invalidated"])
        group_metrics["portfolio_metrics_valid"] = bool(complete)
        group_metrics["portfolio_metrics_status"] = (
            "complete_simplified_mark_to_market" if complete else "incomplete_portfolio_coverage"
        )
        if not complete:
            metrics["partial_portfolio_diagnostics"] = {
                "status": "partial_period_only_not_research_feedback",
                **{key: group_metrics[key] for key in performance_keys},
            }
            for key in performance_keys:
                group_metrics[key] = "" if isinstance(group_metrics[key], str) else float("nan")
        metrics["legacy_group_backtest"] = legacy_metrics
        metrics["group_backtest"] = group_metrics
        tables.update(
            {
                "group_returns": group_returns,
                "group_nav": group_nav,
                "long_short_daily": long_short_daily,
                "long_only_daily": long_only_daily,
                "group_labels": group_labels.to_frame("group"),
                "quantile_coverage": quantile_coverage,
                "universe_reference_daily": universe_reference.to_frame(),
                "legacy_group_returns": legacy_group_returns,
                "legacy_group_nav": legacy_group_nav,
                "legacy_long_short_daily": legacy_long_short,
                "legacy_long_only_daily": legacy_long_only,
                "legacy_group_labels": legacy_group_labels.to_frame("group"),
            }
        )
        if benchmark_returns is not None:
            tables["benchmark_returns_daily"] = benchmark_returns.to_frame()
    else:
        raise ValueError(f"unsupported portfolio_mode: {cfg.portfolio_mode}")

    if cfg.enable_alphalens:
        alphalens_result = run_alphalens_analysis(
            factor=factor,
            price_panel=price_panel,
            periods=cfg.alphalens_periods,
            quantiles=cfg.alphalens_quantiles,
            max_loss=cfg.alphalens_max_loss,
            make_tearsheet=False,
        )
        if "metrics" in alphalens_result:
            metrics["alphalens"] = alphalens_result["metrics"]
            tables.update(alphalens_result["tables"])
        else:
            metrics["alphalens"] = alphalens_result
    else:
        metrics["alphalens"] = {"status": "disabled"}

    return {"metrics": metrics, "tables": tables}
