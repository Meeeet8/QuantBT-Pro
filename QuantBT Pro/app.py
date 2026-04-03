"""
QuantBT Pro — No-Code Strategy Backtesting Dashboard
=====================================================
Run with:  streamlit run app.py
"""

import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ── Page config (must be first Streamlit call) ────────────────────────────
st.set_page_config(
    page_title="QuantBT Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Source modules ────────────────────────────────────────────────────────
from src.data_engine import fetch_ohlcv, get_periods_per_year, INTERVAL_LIMITS
from src.tickers import ALL_LABELS, LABEL_TO_TICKER, TICKER_TO_LABEL, DEFAULT_LABEL, CATEGORIES
from src.strategies import (
    STRATEGY_MAP,
    STRATEGY_DEFAULTS,
    STRESS_GRIDS,
    custom_formula_strategy,
    FORMULA_HELP,
)
from src.backtester import run_backtest
from src.metrics import calculate_all, scalar_metrics
from src.charts import (
    price_chart,
    equity_chart,
    drawdown_chart,
    stress_heatmap,
    monthly_returns_heatmap,
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
[data-testid="stAppViewContainer"] {
    background: #0e1117;
}
[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #1e2636;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #161b27;
    border: 1px solid #1e2636;
    border-radius: 10px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"]  { color: #6c7086 !important; font-size: 0.78rem; }
[data-testid="stMetricValue"]  { color: #cdd6f4 !important; font-size: 1.35rem; font-weight: 700; }
[data-testid="stMetricDelta"]  { font-size: 0.8rem; }

/* ── Tabs ── */
[data-baseweb="tab-list"] { gap: 6px; background: transparent; }
[data-baseweb="tab"] {
    background: #161b27;
    border-radius: 8px 8px 0 0;
    color: #6c7086;
    border: 1px solid #1e2636;
    font-weight: 500;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: #1e2636 !important;
    color: #cdd6f4 !important;
    border-bottom-color: transparent !important;
}

/* ── Buttons ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #00d4aa 0%, #4fa3ff 100%);
    color: #0e1117;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.6rem;
    width: 100%;
    transition: opacity 0.2s;
}
[data-testid="stButton"] > button:hover { opacity: 0.88; }

/* ── Section headers ── */
.section-header {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #6c7086;
    text-transform: uppercase;
    margin: 1.1rem 0 0.4rem 0;
}

/* ── Trade log table ── */
.win-row  { color: #00d4aa !important; }
.loss-row { color: #ff4d6a !important; }

/* ── Welcome banner ── */
.welcome-box {
    background: linear-gradient(135deg, #161b27 0%, #1e2636 100%);
    border: 1px solid #1e2636;
    border-radius: 14px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin-top: 2rem;
}
.welcome-box h2 { color: #cdd6f4; margin-bottom: 0.5rem; }
.welcome-box p  { color: #6c7086; }
</style>
""",
    unsafe_allow_html=True,
)

# ── Session-state initialisation ─────────────────────────────────────────
for key, default in {
    "df":             None,
    "result":         None,
    "df_enriched":    None,
    "strategy_name":  None,
    "ticker":         "",
    "interval":       "1d",
    "stress_results": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 QuantBT Pro")
    st.caption("No-Code Strategy Backtesting Dashboard")
    st.divider()

    # ── DATA ENGINE ────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">🗄 Data Engine</p>', unsafe_allow_html=True)

    # ── Ticker picker ──────────────────────────────────────────────────
    # Determine the right default index when coming back from a previous load
    _prev_ticker  = st.session_state.get("ticker", "SPY") or "SPY"
    _default_lbl  = TICKER_TO_LABEL.get(_prev_ticker.upper(), DEFAULT_LABEL)
    _default_idx  = ALL_LABELS.index(_default_lbl) if _default_lbl in ALL_LABELS else 0

    selected_label = st.selectbox(
        "Ticker",
        options=ALL_LABELS,
        index=_default_idx,
        help=(
            "Type to search by ticker symbol or company name. "
            f"{len(ALL_LABELS)} instruments across {len(CATEGORIES)} categories."
        ),
    )
    ticker = LABEL_TO_TICKER[selected_label]

    # ── Optional override for any ticker not in the list ──────────────
    custom_ticker = st.text_input(
        "…or type a custom ticker",
        value="",
        placeholder="e.g. PLTR, ETH-USD, 9988.HK",
        help="Overrides the selection above if non-empty.",
    )
    if custom_ticker.strip():
        ticker = custom_ticker.strip().upper()

    # Show the resolved ticker clearly
    st.caption(f"**Selected:** `{ticker}`")

    interval = st.selectbox(
        "Timeframe",
        ["1d", "1h", "15m", "5m"],
        index=0,
        help="Intraday data has limited history via yfinance.",
    )
    st.caption(INTERVAL_LIMITS.get(interval, ""))

    default_end   = date.today()
    default_start = default_end - timedelta(days=365 * 3)
    col_s, col_e  = st.columns(2)
    with col_s:
        start_date = st.date_input("Start", value=default_start)
    with col_e:
        end_date = st.date_input("End", value=default_end)

    load_clicked = st.button("⬇  Load Data", key="load_data")

    if load_clicked:
        if not ticker:
            st.error("Please select or enter a ticker symbol.")
        else:
            with st.spinner(f"Fetching {ticker.upper()} …"):
                df, err = fetch_ohlcv(
                    ticker.upper(),
                    str(start_date),
                    str(end_date),
                    interval,
                )
            if err:
                st.error(err)
            else:
                st.session_state.df            = df
                st.session_state.ticker        = ticker.upper()
                st.session_state.interval      = interval
                st.session_state.result        = None
                st.session_state.df_enriched   = None
                st.session_state.stress_results = None
                st.success(f"Loaded {len(df):,} bars for {ticker.upper()}")

    # ── STRATEGY BUILDER ───────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-header">⚙️ Strategy Builder</p>', unsafe_allow_html=True)

    strategy_name = st.selectbox("Strategy", list(STRATEGY_MAP.keys()))

    strategy_params: dict = {}

    if strategy_name == "SMA Crossover":
        c1, c2 = st.columns(2)
        strategy_params["short"] = c1.number_input("Short SMA", 2, 500, 20)
        strategy_params["long"]  = c2.number_input("Long SMA",  2, 500, 50)

    elif strategy_name == "EMA Crossover":
        c1, c2 = st.columns(2)
        strategy_params["short"] = c1.number_input("Short EMA", 2, 500, 9)
        strategy_params["long"]  = c2.number_input("Long EMA",  2, 500, 21)

    elif strategy_name == "MACD":
        c1, c2, c3 = st.columns(3)
        strategy_params["fast"]          = c1.number_input("Fast",   2, 200, 12)
        strategy_params["slow"]          = c2.number_input("Slow",   2, 200, 26)
        strategy_params["signal_period"] = c3.number_input("Signal", 2, 100,  9)

    elif strategy_name == "RSI Mean Reversion":
        strategy_params["period"]     = st.number_input("RSI Period", 2, 100, 14)
        c1, c2 = st.columns(2)
        strategy_params["oversold"]   = c1.number_input("Oversold",   1,  49, 30)
        strategy_params["overbought"] = c2.number_input("Overbought", 51, 99, 70)

    elif strategy_name == "Bollinger Bands":
        strategy_params["period"]   = st.number_input("BB Period",   2, 200, 20)
        strategy_params["std_mult"] = st.slider(     "Std Dev",    0.5, 4.0, 2.0, 0.25)

    elif strategy_name == "Custom Formula":
        with st.expander("📖 Available Variables & Syntax"):
            st.markdown(FORMULA_HELP)
        strategy_params["entry_formula"] = st.text_area(
            "Entry Formula",
            value="(Close > SMA_20) & (RSI_14 < 50)",
            height=68,
        )
        strategy_params["exit_formula"] = st.text_area(
            "Exit Formula",
            value="(Close < SMA_20) | (RSI_14 > 70)",
            height=68,
        )

    # ── RISK MANAGEMENT ────────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-header">🛡 Risk Management</p>', unsafe_allow_html=True)

    sl_pct = st.slider("Stop Loss (%)",   0.0, 20.0, 0.0, 0.5,
                        help="0 = disabled") / 100.0
    tp_pct = st.slider("Take Profit (%)", 0.0, 50.0, 0.0, 0.5,
                        help="0 = disabled") / 100.0

    st.divider()
    run_clicked = st.button("▶  Run Backtest", key="run_backtest")


# ── MAIN CONTENT ──────────────────────────────────────────────────────────

# Header
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("# 📊 QuantBT Pro")
    st.caption("Professional-grade strategy backtesting — no code required.")
with col_h2:
    if st.session_state.df is not None:
        df_disp = st.session_state.df
        ticker_disp = st.session_state.ticker
        st.metric(
            "Loaded",
            f"{ticker_disp}",
            f"{len(df_disp):,} bars  ·  {st.session_state.interval}",
        )

# ── Run backtest ─────────────────────────────────────────────────────────
if run_clicked:
    df = st.session_state.df
    if df is None:
        st.warning("Please load data first (click **⬇ Load Data**).")
    else:
        fn = STRATEGY_MAP[strategy_name]
        with st.spinner("Running backtest …"):
            try:
                if strategy_name == "Custom Formula":
                    df_enr, signals = fn(df, **strategy_params)
                else:
                    df_enr, signals = fn(df, **strategy_params)

                result = run_backtest(df_enr, signals, sl_pct=sl_pct, tp_pct=tp_pct)
                st.session_state.result        = result
                st.session_state.df_enriched   = df_enr
                st.session_state.strategy_name = strategy_name
                st.session_state.stress_results = None   # reset on new run
            except ValueError as exc:
                st.error(f"Strategy error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")

# ── No data yet — welcome screen ──────────────────────────────────────────
if st.session_state.df is None:
    st.markdown(
        """
<div class="welcome-box">
<h2>Welcome to QuantBT Pro</h2>
<p>Use the sidebar to load market data, choose a strategy, set your risk
parameters, and click <strong>Run Backtest</strong>.</p>
<br/>
<p>Supports <b>SMA/EMA Crossovers · MACD · RSI · Bollinger Bands · Custom Formulas</b></p>
<p>with <b>Stop Loss / Take Profit · Equity Curve · Trade Log · Stress Test</b></p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()

# ── Data loaded but no backtest yet ───────────────────────────────────────
if st.session_state.result is None:
    df = st.session_state.df
    st.info(
        f"Data loaded: **{len(df):,} bars** from "
        f"{df.index[0].date()} to {df.index[-1].date()}. "
        "Configure a strategy in the sidebar and click **▶ Run Backtest**."
    )
    st.dataframe(
        df.tail(10).style.format("{:.4f}", subset=["Open", "High", "Low", "Close"]),
        use_container_width=True,
    )
    st.stop()

# ── Results available — render tabs ──────────────────────────────────────
result        = st.session_state.result
df_enr        = st.session_state.df_enriched
equity        = result["equity"]
buy_hold      = result["buy_hold"]
trades        = result["trades"]
strat_name    = st.session_state.strategy_name
ticker_disp   = st.session_state.ticker
ppy           = get_periods_per_year(st.session_state.interval)

metrics = calculate_all(equity, buy_hold, trades, ppy)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 Performance", "📋 Trade Log", "🗓 Monthly Returns", "🔬 Stress Test"]
)

# ────────────────────────────────────────────────────────────────────────────
# TAB 1 — Performance Dashboard
# ────────────────────────────────────────────────────────────────────────────
with tab1:
    # ── KPI row 1 ───────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Total Return",
        metrics["Total Return"],
        delta=f"B&H: {metrics['Buy & Hold Return']}",
    )
    k2.metric("CAGR", metrics["CAGR"])
    k3.metric("Sharpe Ratio", metrics["Sharpe Ratio"])
    k4.metric("Max Drawdown", metrics["Max Drawdown"])

    st.write("")  # spacer

    # ── KPI row 2 ───────────────────────────────────────────────────────────
    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Win Rate",       metrics["Win Rate"])
    k6.metric("Profit Factor",  metrics["Profit Factor"])
    k7.metric("Total Trades",   metrics["Total Trades"])
    k8.metric("Calmar Ratio",   metrics["Calmar Ratio"])

    st.write("")

    # ── Equity curve ────────────────────────────────────────────────────────
    st.plotly_chart(
        equity_chart(equity, buy_hold, strat_name),
        use_container_width=True,
    )

    # ── Drawdown ────────────────────────────────────────────────────────────
    st.plotly_chart(drawdown_chart(equity), use_container_width=True)

    # ── Price + Indicators ──────────────────────────────────────────────────
    st.plotly_chart(
        price_chart(df_enr, trades, strat_name, ticker_disp),
        use_container_width=True,
    )

    # ── Extra metrics in an expander ────────────────────────────────────────
    with st.expander("🔎 Full Metrics Table"):
        extra = {
            "Avg Trade Return": metrics["Avg Trade Return"],
            "Avg Bars Held":    metrics["Avg Bars Held"],
            "Buy & Hold Return": metrics["Buy & Hold Return"],
        }
        st.table(pd.DataFrame.from_dict(extra, orient="index", columns=["Value"]))


# ────────────────────────────────────────────────────────────────────────────
# TAB 2 — Trade Log
# ────────────────────────────────────────────────────────────────────────────
with tab2:
    if not trades:
        st.info("No completed trades for this configuration.")
    else:
        trade_df = pd.DataFrame(trades)
        trade_df["Entry Date"] = pd.to_datetime(trade_df["Entry Date"]).dt.strftime("%Y-%m-%d")
        trade_df["Exit Date"]  = pd.to_datetime(trade_df["Exit Date"]).dt.strftime("%Y-%m-%d")

        wins  = (trade_df["PnL %"] > 0).sum()
        total = len(trade_df)

        st.markdown(
            f"**{total} trades** — "
            f"<span style='color:#00d4aa'>{wins} wins</span> / "
            f"<span style='color:#ff4d6a'>{total - wins} losses</span>",
            unsafe_allow_html=True,
        )
        st.write("")

        # Colour-code profitable / losing rows
        def _row_colour(row):
            colour = "#00d4aa22" if row["PnL %"] > 0 else "#ff4d6a22"
            return [f"background-color: {colour}"] * len(row)

        styled = (
            trade_df.style
            .apply(_row_colour, axis=1)
            .format({"PnL %": "{:.2f}%", "PnL $": "${:.2f}",
                     "Entry Price": "{:.4f}", "Exit Price": "{:.4f}"})
            .set_properties(**{"color": "#cdd6f4"})
        )
        st.dataframe(styled, use_container_width=True, height=500)

        # Download button
        csv = trade_df.to_csv(index=False)
        st.download_button(
            "⬇  Download Trade Log (CSV)",
            data=csv,
            file_name=f"{ticker_disp}_{strat_name.replace(' ', '_')}_trades.csv",
            mime="text/csv",
        )


# ────────────────────────────────────────────────────────────────────────────
# TAB 3 — Monthly Returns
# ────────────────────────────────────────────────────────────────────────────
with tab3:
    try:
        st.plotly_chart(monthly_returns_heatmap(equity), use_container_width=True)
    except Exception:
        st.info("Monthly return heatmap requires at least 2 months of equity data.")


# ────────────────────────────────────────────────────────────────────────────
# TAB 4 — Stress Test
# ────────────────────────────────────────────────────────────────────────────
with tab4:
    if strat_name == "Custom Formula":
        st.info(
            "Stress test is not available for the Custom Formula strategy. "
            "Select a parametric strategy (e.g. SMA Crossover, RSI) and re-run."
        )
    elif strat_name not in STRESS_GRIDS:
        st.info("No stress-test grid defined for this strategy.")
    else:
        p1_name, p1_vals, p2_name, p2_vals = STRESS_GRIDS[strat_name]
        total_combos = len(p1_vals) * len(p2_vals)

        st.markdown(
            f"Sweep **{p1_name}** ∈ {p1_vals} × **{p2_name}** ∈ {p2_vals} "
            f"→ **{total_combos} backtests**."
        )

        metric_choice = st.selectbox(
            "Optimisation metric",
            ["Sharpe", "Total Return", "CAGR", "Win Rate", "Profit Factor"],
            key="stress_metric",
        )
        include_risk = st.checkbox(
            "Apply current SL / TP settings", value=False, key="stress_risk"
        )

        run_stress = st.button("🔬 Run Stress Test", key="run_stress")

        if run_stress:
            df_bt = st.session_state.df
            fn    = STRATEGY_MAP[strat_name]
            _sl   = sl_pct if include_risk else 0.0
            _tp   = tp_pct if include_risk else 0.0

            rows  = []
            prog  = st.progress(0, text="Running parameter sweep …")
            total = len(p1_vals) * len(p2_vals)
            done  = 0

            for v1 in p1_vals:
                for v2 in p2_vals:
                    # Build params (merge current UI params, override sweep vars)
                    params = dict(STRATEGY_DEFAULTS[strat_name])
                    params[p1_name] = v1
                    params[p2_name] = v2

                    # Skip invalid crossover combos
                    if strat_name in ("SMA Crossover", "EMA Crossover"):
                        if params.get("short", 0) >= params.get("long", 0):
                            done += 1
                            prog.progress(done / total)
                            continue
                    if strat_name == "MACD":
                        if params.get("fast", 0) >= params.get("slow", 0):
                            done += 1
                            prog.progress(done / total)
                            continue

                    try:
                        df_e, sigs = fn(df_bt, **params)
                        res = run_backtest(df_e, sigs, sl_pct=_sl, tp_pct=_tp)
                        sm  = scalar_metrics(res["equity"], res["trades"], ppy)
                        rows.append(
                            {
                                p1_name: v1,
                                p2_name: v2,
                                "Sharpe":        round(sm["Sharpe"], 3),
                                "Total Return":  round(sm["Total Return"] * 100, 2),
                                "CAGR":          round(sm["CAGR"] * 100, 2),
                                "Win Rate":      round(sm["Win Rate"] * 100, 2),
                                "Profit Factor": round(sm["Profit Factor"], 3),
                                "Max Drawdown":  round(sm["Max Drawdown"] * 100, 2),
                                "Trades":        len(res["trades"]),
                            }
                        )
                    except Exception:
                        pass

                    done += 1
                    prog.progress(done / total)

            prog.empty()

            if rows:
                st.session_state.stress_results = {
                    "df":     pd.DataFrame(rows),
                    "p1":     p1_name,
                    "p2":     p2_name,
                    "metric": metric_choice,
                }
                st.success(f"Completed {len(rows)} valid backtests.")
            else:
                st.warning("No valid results — check strategy parameters.")

        # ── Display stress results ─────────────────────────────────────────
        sr = st.session_state.stress_results
        if sr is not None:
            metric_key = st.selectbox(
                "Display metric",
                ["Sharpe", "Total Return", "CAGR", "Win Rate", "Profit Factor"],
                index=["Sharpe", "Total Return", "CAGR", "Win Rate", "Profit Factor"]
                    .index(sr["metric"]),
                key="stress_display_metric",
            )
            st.plotly_chart(
                stress_heatmap(sr["df"], sr["p1"], sr["p2"], metric_key),
                use_container_width=True,
            )

            # Best configuration
            best_row = sr["df"].sort_values(metric_key, ascending=False).iloc[0]
            st.markdown("#### 🏆 Best Configuration")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(sr["p1"],     str(best_row[sr["p1"]]))
            c2.metric(sr["p2"],     str(best_row[sr["p2"]]))
            c3.metric(metric_key,   str(best_row[metric_key]))
            c4.metric("Trades",     str(int(best_row["Trades"])))

            with st.expander("📋 Full Results Table"):
                st.dataframe(
                    sr["df"].sort_values(metric_key, ascending=False).reset_index(drop=True),
                    use_container_width=True,
                )

            csv_stress = sr["df"].to_csv(index=False)
            st.download_button(
                "⬇  Download Stress Test Results (CSV)",
                data=csv_stress,
                file_name=f"{ticker_disp}_{strat_name.replace(' ', '_')}_stress.csv",
                mime="text/csv",
            )
