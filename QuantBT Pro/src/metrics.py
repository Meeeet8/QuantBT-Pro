"""
Performance metric calculators.

All functions accept pandas Series / Python lists and return plain Python
scalars so they can be displayed directly in Streamlit st.metric() widgets.
"""

import numpy as np
import pandas as pd


def total_return(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] == 0:
        return 0.0
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    n = len(equity)
    if n < 2 or equity.iloc[0] == 0:
        return 0.0
    years = n / periods_per_year
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def sharpe_ratio(
    equity: pd.Series,
    risk_free_annual: float = 0.02,
    periods_per_year: int = 252,
) -> float:
    returns = equity.pct_change().dropna()
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    rf_per_period = risk_free_annual / periods_per_year
    excess = returns - rf_per_period
    return float((excess.mean() / excess.std()) * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    rolling_max = equity.cummax()
    dd = (equity - rolling_max) / rolling_max
    return float(dd.min())


def win_rate(trades: list) -> float:
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t["PnL %"] > 0)
    return wins / len(trades)


def profit_factor(trades: list) -> float:
    if not trades:
        return 0.0
    gross_profit = sum(t["PnL %"] for t in trades if t["PnL %"] > 0)
    gross_loss = abs(sum(t["PnL %"] for t in trades if t["PnL %"] < 0))
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def avg_trade_return(trades: list) -> float:
    if not trades:
        return 0.0
    return float(np.mean([t["PnL %"] for t in trades]))


def avg_bars_held(trades: list) -> float:
    if not trades:
        return 0.0
    return float(np.mean([t["Bars Held"] for t in trades]))


def calmar_ratio(equity: pd.Series, periods_per_year: int = 252) -> float:
    c = cagr(equity, periods_per_year)
    mdd = abs(max_drawdown(equity))
    if mdd == 0:
        return float("inf") if c > 0 else 0.0
    return c / mdd


def calculate_all(
    equity: pd.Series,
    buy_hold: pd.Series,
    trades: list,
    periods_per_year: int = 252,
) -> dict:
    """
    Return a dict of labelled metric strings suitable for display.
    """
    tr   = total_return(equity)
    bh_r = total_return(buy_hold)
    c    = cagr(equity, periods_per_year)
    sr   = sharpe_ratio(equity, periods_per_year=periods_per_year)
    mdd  = max_drawdown(equity)
    wr   = win_rate(trades)
    pf   = profit_factor(trades)
    cal  = calmar_ratio(equity, periods_per_year)
    avg  = avg_trade_return(trades)
    bars = avg_bars_held(trades)

    def pct(v):
        return f"{v * 100:.2f} %"

    def num(v, decimals=2):
        if v == float("inf"):
            return "∞"
        return f"{v:.{decimals}f}"

    return {
        "Total Return":      pct(tr),
        "Buy & Hold Return": pct(bh_r),
        "CAGR":              pct(c),
        "Sharpe Ratio":      num(sr),
        "Max Drawdown":      pct(mdd),
        "Win Rate":          pct(wr),
        "Profit Factor":     num(pf),
        "Calmar Ratio":      num(cal),
        "Total Trades":      str(len(trades)),
        "Avg Trade Return":  pct(avg / 100.0),
        "Avg Bars Held":     f"{bars:.1f}",
    }


def scalar_metrics(
    equity: pd.Series,
    trades: list,
    periods_per_year: int = 252,
) -> dict:
    """Raw scalar values (floats) — used internally for the stress test."""
    return {
        "Total Return": total_return(equity),
        "CAGR":         cagr(equity, periods_per_year),
        "Sharpe":       sharpe_ratio(equity, periods_per_year=periods_per_year),
        "Max Drawdown": max_drawdown(equity),
        "Win Rate":     win_rate(trades),
        "Profit Factor": profit_factor(trades),
    }
