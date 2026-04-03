"""
Long-only event-driven backtester.

Execution model
---------------
- Trades execute at the CLOSE of the signal bar (a common simplification
  acceptable for end-of-day data; introduces minimal look-ahead for daily).
- All-in / all-out sizing: 100 % of current capital deployed per trade.
- Compound returns: profits are reinvested.
- Stop-loss and take-profit are evaluated at each bar against the running
  mark-to-market price; once breached the position closes at the target
  price (not the bar close), giving a realistic fill assumption.
"""

import numpy as np
import pandas as pd


def run_backtest(
    df: pd.DataFrame,
    signals: pd.Series,
    sl_pct: float = 0.0,
    tp_pct: float = 0.0,
    initial_capital: float = 10_000.0,
) -> dict:
    """
    Parameters
    ----------
    df              : OHLCV DataFrame (must contain 'Close').
    signals         : Integer Series (1 = buy, -1 = sell/exit, 0 = hold).
    sl_pct          : Stop-loss as a decimal fraction (0.02 → 2 %).
                      Use 0 or None to disable.
    tp_pct          : Take-profit as a decimal fraction (0.05 → 5 %).
                      Use 0 or None to disable.
    initial_capital : Starting portfolio value in USD.

    Returns
    -------
    dict with keys:
        equity      – pd.Series of portfolio value over time
        buy_hold    – pd.Series of buy-and-hold portfolio value
        trades      – list[dict] with one entry per completed trade
        signals     – the original signals series (for charting)
    """
    close = df["Close"].values
    dates = df.index
    n = len(close)

    sl_active = bool(sl_pct and sl_pct > 0)
    tp_active = bool(tp_pct and tp_pct > 0)

    position = 0          # 0 = flat, 1 = long
    entry_price = 0.0
    entry_capital = initial_capital
    entry_idx = 0
    capital = initial_capital

    equity = np.full(n, np.nan)
    equity[0] = capital

    trades: list[dict] = []

    for i in range(1, n):
        price = float(close[i])
        sig = int(signals.iloc[i])

        exit_reason = None
        exit_price = price

        if position == 0:
            equity[i] = capital
            if sig == 1:
                position = 1
                entry_price = price
                entry_capital = capital
                entry_idx = i

        else:  # position == 1
            pnl_frac = (price - entry_price) / entry_price

            if sl_active and pnl_frac <= -sl_pct:
                exit_reason = "Stop Loss"
                exit_price = entry_price * (1.0 - sl_pct)
            elif tp_active and pnl_frac >= tp_pct:
                exit_reason = "Take Profit"
                exit_price = entry_price * (1.0 + tp_pct)
            elif sig == -1:
                exit_reason = "Signal"
                exit_price = price

            if exit_reason:
                actual_frac = (exit_price - entry_price) / entry_price
                capital = entry_capital * (1.0 + actual_frac)
                trades.append(
                    {
                        "Entry Date":  dates[entry_idx],
                        "Exit Date":   dates[i],
                        "Entry Price": round(entry_price, 4),
                        "Exit Price":  round(exit_price, 4),
                        "PnL %":       round(actual_frac * 100.0, 2),
                        "PnL $":       round(entry_capital * actual_frac, 2),
                        "Exit Reason": exit_reason,
                        "Bars Held":   i - entry_idx,
                    }
                )
                position = 0
                equity[i] = capital
            else:
                # Mark-to-market while in position
                equity[i] = entry_capital * (1.0 + pnl_frac)

    # Close any open position at the last bar
    if position == 1:
        exit_price = float(close[-1])
        actual_frac = (exit_price - entry_price) / entry_price
        capital = entry_capital * (1.0 + actual_frac)
        trades.append(
            {
                "Entry Date":  dates[entry_idx],
                "Exit Date":   dates[-1],
                "Entry Price": round(entry_price, 4),
                "Exit Price":  round(exit_price, 4),
                "PnL %":       round(actual_frac * 100.0, 2),
                "PnL $":       round(entry_capital * actual_frac, 2),
                "Exit Reason": "End of Period",
                "Bars Held":   n - 1 - entry_idx,
            }
        )
        equity[-1] = capital

    # Forward-fill any NaN gaps (shouldn't normally occur)
    equity_series = pd.Series(equity, index=dates).ffill().fillna(initial_capital)

    # Buy-and-hold benchmark
    buy_hold_series = pd.Series(
        (close / close[0]) * initial_capital, index=dates
    )

    return {
        "equity":    equity_series,
        "buy_hold":  buy_hold_series,
        "trades":    trades,
        "signals":   signals,
    }
