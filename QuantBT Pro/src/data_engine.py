import yfinance as yf
import pandas as pd
import streamlit as st


INTERVAL_LIMITS = {
    "1d":  "Up to 20+ years of history.",
    "1h":  "Up to ~730 days of history (yfinance limit).",
    "15m": "Up to ~60 days of history (yfinance limit).",
    "5m":  "Up to ~60 days of history (yfinance limit).",
}

PERIODS_PER_YEAR = {
    "1d":  252,
    "1h":  252 * 7,
    "15m": 252 * 26,
    "5m":  252 * 78,
}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ohlcv(ticker: str, start: str, end: str, interval: str = "1d"):
    """
    Fetch OHLCV data from yfinance.
    Returns (DataFrame, error_string). On success error_string is None.
    """
    try:
        raw = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            progress=False,
            auto_adjust=True,
            multi_level_index=False,
        )
    except Exception as e:
        # Fallback: older yfinance versions don't support multi_level_index kwarg
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                interval=interval,
                progress=False,
                auto_adjust=True,
            )
        except Exception as e2:
            return None, f"Download failed: {e2}"

    if raw is None or raw.empty:
        return None, (
            f"No data returned for '{ticker}'. "
            "Check the ticker symbol and date range."
        )

    # Flatten multi-level columns that newer yfinance sometimes returns
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    # Keep standard OHLCV columns
    available = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
    if "Close" not in available:
        return None, "Downloaded data is missing the 'Close' column."

    df = raw[available].copy()

    # Normalise timezone: strip tz info to keep things simple
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    df.dropna(subset=["Close"], inplace=True)

    if len(df) < 30:
        return None, (
            f"Only {len(df)} rows returned — too few to run a meaningful backtest. "
            "Widen your date range or choose a higher timeframe."
        )

    return df, None


def get_periods_per_year(interval: str) -> int:
    return PERIODS_PER_YEAR.get(interval, 252)
