import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Core indicator functions (pure, operate on Series / DataFrame)
# ---------------------------------------------------------------------------

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff(1)
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def macd_indicator(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
):
    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal_period)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    std_mult: float = 2.0,
):
    middle = sma(series, period)
    rolling_std = series.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + std_mult * rolling_std
    lower = middle - std_mult * rolling_std
    return upper, middle, lower


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


# ---------------------------------------------------------------------------
# Convenience: inject a standard indicator set into a DataFrame copy
# ---------------------------------------------------------------------------

CUSTOM_FORMULA_PERIODS = {
    "sma": [10, 20, 50, 100, 200],
    "ema": [9, 21, 50],
    "rsi": [14, 21],
    "macd": (12, 26, 9),
    "bb": (20, 2.0),
}


def add_indicator_suite(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds the full indicator suite used by the Custom Formula strategy.
    Returns a copy with extra columns.
    """
    df = df.copy()
    close = df["Close"]

    for p in CUSTOM_FORMULA_PERIODS["sma"]:
        df[f"SMA_{p}"] = sma(close, p)

    for p in CUSTOM_FORMULA_PERIODS["ema"]:
        df[f"EMA_{p}"] = ema(close, p)

    for p in CUSTOM_FORMULA_PERIODS["rsi"]:
        df[f"RSI_{p}"] = rsi(close, p)
    df["RSI"] = df["RSI_14"]

    fast, slow, sig = CUSTOM_FORMULA_PERIODS["macd"]
    df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = macd_indicator(
        close, fast, slow, sig
    )

    period, std_m = CUSTOM_FORMULA_PERIODS["bb"]
    df["BB_Upper"], df["BB_Middle"], df["BB_Lower"] = bollinger_bands(
        close, period, std_m
    )

    df["ATR_14"] = atr(df, 14)
    return df
