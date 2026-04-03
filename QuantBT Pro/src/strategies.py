"""
Strategy signal generators.

Each function receives a raw OHLCV DataFrame and returns:
  (enriched_df, signal_series)

signal_series values:
   1  → enter long
  -1  → exit long (or do not enter)
   0  → no new action
"""

import numpy as np
import pandas as pd

from .indicators import (
    sma,
    ema,
    rsi,
    macd_indicator,
    bollinger_bands,
    add_indicator_suite,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _position_signal(raw: pd.Series) -> pd.Series:
    """
    Convert a raw regime series (1 = bullish, -1 = bearish) into a
    transition signal:  1 on first bar of bullish regime, -1 on first bar
    of bearish regime, 0 otherwise.
    """
    sig = pd.Series(0, index=raw.index, dtype=int)
    sig[raw == 1] = 1
    sig[raw == -1] = -1
    return sig


# ---------------------------------------------------------------------------
# Trend strategies
# ---------------------------------------------------------------------------

def sma_crossover(df: pd.DataFrame, short: int = 20, long: int = 50):
    df = df.copy()
    df["SMA_Short"] = sma(df["Close"], short)
    df["SMA_Long"] = sma(df["Close"], long)

    regime = pd.Series(0, index=df.index, dtype=int)
    regime[df["SMA_Short"] > df["SMA_Long"]] = 1
    regime[df["SMA_Short"] <= df["SMA_Long"]] = -1

    return df, _position_signal(regime)


def ema_crossover(df: pd.DataFrame, short: int = 9, long: int = 21):
    df = df.copy()
    df["EMA_Short"] = ema(df["Close"], short)
    df["EMA_Long"] = ema(df["Close"], long)

    regime = pd.Series(0, index=df.index, dtype=int)
    regime[df["EMA_Short"] > df["EMA_Long"]] = 1
    regime[df["EMA_Short"] <= df["EMA_Long"]] = -1

    return df, _position_signal(regime)


def macd_strategy(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
):
    df = df.copy()
    df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = macd_indicator(
        df["Close"], fast, slow, signal_period
    )

    regime = pd.Series(0, index=df.index, dtype=int)
    regime[df["MACD"] > df["MACD_Signal"]] = 1
    regime[df["MACD"] <= df["MACD_Signal"]] = -1

    return df, _position_signal(regime)


# ---------------------------------------------------------------------------
# Mean-reversion strategies
# ---------------------------------------------------------------------------

def rsi_strategy(
    df: pd.DataFrame,
    period: int = 14,
    oversold: int = 30,
    overbought: int = 70,
):
    df = df.copy()
    df["RSI"] = rsi(df["Close"], period)

    sig = pd.Series(0, index=df.index, dtype=int)
    # Entry: RSI crosses from below oversold back above it
    below = df["RSI"] < oversold
    above_ob = df["RSI"] > overbought
    sig[below] = 1
    sig[above_ob] = -1

    return df, sig


def bollinger_strategy(
    df: pd.DataFrame,
    period: int = 20,
    std_mult: float = 2.0,
):
    df = df.copy()
    df["BB_Upper"], df["BB_Middle"], df["BB_Lower"] = bollinger_bands(
        df["Close"], period, std_mult
    )

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[df["Close"] <= df["BB_Lower"]] = 1
    sig[df["Close"] >= df["BB_Upper"]] = -1

    return df, sig


# ---------------------------------------------------------------------------
# Custom formula strategy
# ---------------------------------------------------------------------------

FORMULA_HELP = """
**Available variables:**

| Variable | Description |
|---|---|
| `Close` `Open` `High` `Low` `Volume` | OHLCV columns |
| `SMA_10` `SMA_20` `SMA_50` `SMA_100` `SMA_200` | Simple Moving Averages |
| `EMA_9` `EMA_21` `EMA_50` | Exponential Moving Averages |
| `RSI` `RSI_14` `RSI_21` | Relative Strength Index |
| `MACD` `MACD_Signal` `MACD_Hist` | MACD components |
| `BB_Upper` `BB_Middle` `BB_Lower` | Bollinger Bands (20, 2) |
| `ATR_14` | Average True Range |

**Operators:** `>` `<` `>=` `<=` `==` `!=` `&` `|` `~`

**Examples:**
- Entry: `(Close > SMA_20) & (RSI_14 < 50)`
- Exit:  `(Close < SMA_20) | (RSI_14 > 70)`
"""

_SAFE_BUILTINS: dict = {}


def custom_formula_strategy(
    df: pd.DataFrame,
    entry_formula: str,
    exit_formula: str,
):
    df = add_indicator_suite(df)

    # Build eval namespace from all DataFrame columns
    ns = {col: df[col] for col in df.columns}
    ns["np"] = np
    ns["pd"] = pd

    try:
        entry_mask = eval(entry_formula, {"__builtins__": _SAFE_BUILTINS}, ns)  # noqa: S307
    except Exception as exc:
        raise ValueError(f"Entry formula error: {exc}") from exc

    try:
        exit_mask = eval(exit_formula, {"__builtins__": _SAFE_BUILTINS}, ns)  # noqa: S307
    except Exception as exc:
        raise ValueError(f"Exit formula error: {exc}") from exc

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[entry_mask.fillna(False).astype(bool)] = 1
    sig[exit_mask.fillna(False).astype(bool)] = -1

    return df, sig


# ---------------------------------------------------------------------------
# Strategy registry (used by the UI)
# ---------------------------------------------------------------------------

STRATEGY_MAP = {
    "SMA Crossover":      sma_crossover,
    "EMA Crossover":      ema_crossover,
    "MACD":               macd_strategy,
    "RSI Mean Reversion": rsi_strategy,
    "Bollinger Bands":    bollinger_strategy,
    "Custom Formula":     custom_formula_strategy,
}

# Default parameter specs for each strategy (used to build the sidebar)
STRATEGY_DEFAULTS = {
    "SMA Crossover":      {"short": 20,  "long": 50},
    "EMA Crossover":      {"short": 9,   "long": 21},
    "MACD":               {"fast": 12,   "slow": 26, "signal_period": 9},
    "RSI Mean Reversion": {"period": 14, "oversold": 30, "overbought": 70},
    "Bollinger Bands":    {"period": 20, "std_mult": 2.0},
    "Custom Formula":     {},
}

# Stress-test parameter grids (param1_name, param1_values, param2_name, param2_values)
STRESS_GRIDS = {
    "SMA Crossover": (
        "short", [5, 10, 20, 30],
        "long",  [20, 50, 100, 200],
    ),
    "EMA Crossover": (
        "short", [5, 9, 21, 30],
        "long",  [21, 50, 100, 200],
    ),
    "MACD": (
        "fast", [8, 10, 12, 16],
        "slow", [21, 24, 26, 30],
    ),
    "RSI Mean Reversion": (
        "period",   [7, 10, 14, 21],
        "oversold", [20, 25, 30, 35],
    ),
    "Bollinger Bands": (
        "period",   [10, 15, 20, 30],
        "std_mult", [1.5, 1.75, 2.0, 2.5],
    ),
}
