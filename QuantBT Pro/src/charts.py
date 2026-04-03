"""
Plotly chart builders.

All functions return a plotly Figure ready to pass to st.plotly_chart().
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

C = {
    "bg":       "#0e1117",
    "paper":    "#161b27",
    "grid":     "#1e2636",
    "text":     "#cdd6f4",
    "subtext":  "#6c7086",
    "green":    "#00d4aa",
    "red":      "#ff4d6a",
    "blue":     "#4fa3ff",
    "yellow":   "#ffd060",
    "purple":   "#c084fc",
    "orange":   "#fb923c",
    "teal":     "#2dd4bf",
}

_LAYOUT_BASE = dict(
    paper_bgcolor=C["paper"],
    plot_bgcolor=C["bg"],
    font=dict(color=C["text"], family="Inter, sans-serif", size=12),
    margin=dict(l=60, r=20, t=50, b=40),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        bordercolor=C["grid"],
        borderwidth=1,
        font=dict(size=11),
    ),
    xaxis=dict(
        gridcolor=C["grid"],
        linecolor=C["grid"],
        rangeslider_visible=False,
        showspikes=True,
        spikecolor=C["subtext"],
        spikedash="dot",
    ),
    yaxis=dict(
        gridcolor=C["grid"],
        linecolor=C["grid"],
        showspikes=True,
        spikecolor=C["subtext"],
        spikedash="dot",
    ),
    hovermode="x unified",
)

_OVERLAY_COLORS = [C["blue"], C["yellow"], C["purple"], C["orange"], C["teal"]]


# ---------------------------------------------------------------------------
# 1. Price + Indicators chart
# ---------------------------------------------------------------------------

def price_chart(
    df: pd.DataFrame,
    trades: list,
    strategy_name: str,
    ticker: str,
) -> go.Figure:
    has_rsi  = any(c.startswith("RSI") for c in df.columns)
    has_macd = "MACD" in df.columns

    n_rows = 1 + int(has_rsi) + int(has_macd)
    row_heights = [0.65] + [0.175] * (n_rows - 1)

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=row_heights,
        subplot_titles=(
            [f"{ticker} — {strategy_name}"]
            + (["RSI"] if has_rsi else [])
            + (["MACD"] if has_macd else [])
        ),
    )

    # ── Candlestick ──────────────────────────────────────────────────────────
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing=dict(fillcolor=C["green"], line=dict(color=C["green"])),
            decreasing=dict(fillcolor=C["red"],   line=dict(color=C["red"])),
            showlegend=False,
        ),
        row=1, col=1,
    )

    # ── Moving average overlays ───────────────────────────────────────────
    overlay_cols = [
        c for c in df.columns
        if c.startswith(("SMA_", "EMA_", "BB_Middle"))
        or c in ("SMA_Short", "SMA_Long", "EMA_Short", "EMA_Long")
    ]
    for idx, col in enumerate(overlay_cols):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                name=col,
                line=dict(color=_OVERLAY_COLORS[idx % len(_OVERLAY_COLORS)], width=1.5),
                opacity=0.85,
            ),
            row=1, col=1,
        )

    # ── Bollinger Bands ───────────────────────────────────────────────────
    if "BB_Upper" in df.columns and "BB_Lower" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_Upper"],
                name="BB Upper",
                line=dict(color=C["purple"], width=1, dash="dot"),
                opacity=0.7,
                showlegend=True,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_Lower"],
                name="BB Lower",
                fill="tonexty",
                fillcolor="rgba(192, 132, 252, 0.08)",
                line=dict(color=C["purple"], width=1, dash="dot"),
                opacity=0.7,
            ),
            row=1, col=1,
        )

    # ── Trade markers ─────────────────────────────────────────────────────
    if trades:
        entry_x = [t["Entry Date"] for t in trades]
        entry_y = [t["Entry Price"] for t in trades]
        exit_x  = [t["Exit Date"] for t in trades]
        exit_y  = [t["Exit Price"] for t in trades]
        exit_colors = [C["green"] if t["PnL %"] >= 0 else C["red"] for t in trades]

        fig.add_trace(
            go.Scatter(
                x=entry_x, y=entry_y,
                mode="markers",
                name="Entry",
                marker=dict(
                    symbol="triangle-up", size=13,
                    color=C["green"],
                    line=dict(width=1, color="white"),
                ),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=exit_x, y=exit_y,
                mode="markers",
                name="Exit",
                marker=dict(
                    symbol="triangle-down", size=13,
                    color=exit_colors,
                    line=dict(width=1, color="white"),
                ),
            ),
            row=1, col=1,
        )

    current_row = 2

    # ── RSI subplot ───────────────────────────────────────────────────────
    if has_rsi:
        rsi_col = "RSI" if "RSI" in df.columns else next(
            c for c in df.columns if c.startswith("RSI")
        )
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df[rsi_col],
                name="RSI", line=dict(color=C["blue"], width=1.5),
            ),
            row=current_row, col=1,
        )
        for level, color in [(70, C["red"]), (30, C["green"]), (50, C["subtext"])]:
            fig.add_shape(
                type="line",
                x0=df.index[0], x1=df.index[-1],
                y0=level, y1=level,
                line=dict(color=color, width=1, dash="dash"),
                row=current_row, col=1,
            )
        fig.update_yaxes(range=[0, 100], row=current_row, col=1)
        current_row += 1

    # ── MACD subplot ──────────────────────────────────────────────────────
    if has_macd:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["MACD"],
                name="MACD", line=dict(color=C["blue"], width=1.5),
            ),
            row=current_row, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["MACD_Signal"],
                name="Signal", line=dict(color=C["red"], width=1.5),
            ),
            row=current_row, col=1,
        )
        hist_vals = df["MACD_Hist"].fillna(0)
        bar_colors = [C["green"] if v >= 0 else C["red"] for v in hist_vals]
        fig.add_trace(
            go.Bar(
                x=df.index, y=hist_vals,
                name="Histogram", marker_color=bar_colors, opacity=0.6,
                showlegend=False,
            ),
            row=current_row, col=1,
        )

    # ── Layout ────────────────────────────────────────────────────────────
    layout = {**_LAYOUT_BASE, "height": 680 + (n_rows - 1) * 120}
    fig.update_layout(**layout)
    fig.update_xaxes(rangeslider_visible=False)

    return fig


# ---------------------------------------------------------------------------
# 2. Equity curve
# ---------------------------------------------------------------------------

def equity_chart(
    equity: pd.Series,
    buy_hold: pd.Series,
    strategy_name: str,
) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=equity.index, y=equity,
            name=f"Strategy ({strategy_name})",
            line=dict(color=C["green"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(0, 212, 170, 0.07)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=buy_hold.index, y=buy_hold,
            name="Buy & Hold",
            line=dict(color=C["blue"], width=2, dash="dot"),
        )
    )

    layout = {
        **_LAYOUT_BASE,
        "title": "Equity Curve vs Buy & Hold",
        "height": 400,
        "yaxis": {**_LAYOUT_BASE["yaxis"], "title": "Portfolio Value ($)"},
        "legend": dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    }
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# 3. Drawdown chart
# ---------------------------------------------------------------------------

def drawdown_chart(equity: pd.Series) -> go.Figure:
    rolling_max = equity.cummax()
    dd = (equity - rolling_max) / rolling_max * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dd.index, y=dd,
            name="Drawdown",
            fill="tozeroy",
            fillcolor="rgba(255, 77, 106, 0.25)",
            line=dict(color=C["red"], width=1.5),
        )
    )
    layout = {
        **_LAYOUT_BASE,
        "title": "Drawdown (%)",
        "height": 250,
        "yaxis": {**_LAYOUT_BASE["yaxis"], "title": "Drawdown (%)"},
    }
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# 4. Stress-test heatmap
# ---------------------------------------------------------------------------

def stress_heatmap(
    results_df: pd.DataFrame,
    param1: str,
    param2: str,
    metric: str = "Sharpe",
) -> go.Figure:
    if results_df.empty:
        return go.Figure()

    pivot = results_df.pivot_table(
        index=param1, columns=param2, values=metric, aggfunc="mean"
    )

    z_text = [
        [f"{v:.2f}" if not np.isnan(v) else "N/A" for v in row]
        for row in pivot.values
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=[str(r) for r in pivot.index],
            colorscale="RdYlGn",
            text=z_text,
            texttemplate="%{text}",
            colorbar=dict(title=metric, tickfont=dict(color=C["text"])),
            hoverongaps=False,
        )
    )

    layout = {
        **_LAYOUT_BASE,
        "title": f"Stress Test — {metric} by {param1} × {param2}",
        "height": 420,
        "xaxis": {**_LAYOUT_BASE["xaxis"], "title": param2},
        "yaxis": {**_LAYOUT_BASE["yaxis"], "title": param1},
    }
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# 5. Monthly returns heatmap
# ---------------------------------------------------------------------------

def monthly_returns_heatmap(equity: pd.Series) -> go.Figure:
    monthly = equity.resample("ME").last().pct_change().dropna() * 100.0
    monthly.index = pd.to_datetime(monthly.index)

    years  = sorted(monthly.index.year.unique())
    months = list(range(1, 13))
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]

    z = []
    text = []
    for yr in years:
        row_z, row_t = [], []
        for mo in months:
            sel = monthly[(monthly.index.year == yr) & (monthly.index.month == mo)]
            val = float(sel.iloc[0]) if not sel.empty else np.nan
            row_z.append(val)
            row_t.append(f"{val:.1f}%" if not np.isnan(val) else "")
        z.append(row_z)
        text.append(row_t)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=month_names,
            y=[str(y) for y in years],
            colorscale="RdYlGn",
            zmid=0,
            text=text,
            texttemplate="%{text}",
            colorbar=dict(title="Return %", tickfont=dict(color=C["text"])),
        )
    )

    layout = {
        **_LAYOUT_BASE,
        "title": "Monthly Returns (%)",
        "height": max(300, 60 + len(years) * 35),
        "xaxis": {**_LAYOUT_BASE["xaxis"], "side": "top"},
    }
    fig.update_layout(**layout)
    return fig
