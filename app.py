import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecast import HORIZONS, LSTM, MIN_CLOSES, RIDGE, ForecastResult, analyze, lstm_available
from market import (
    INDIAN_STOCKS,
    US_STOCKS,
    MarketDataError,
    csv_closes,
    demo_closes,
    fetch_closes,
    indian_symbol,
    stock_currency,
)

LOG = logging.getLogger(__name__)
PERIODS = {"1 year": "1y", "2 years": "2y", "5 years": "5y"}
YAHOO = "Yahoo Finance"
UPLOAD = "Upload CSV"
DEMO = "Offline demo"
CUSTOM = "Custom Indian ticker"
GREEN = "#087967"
BLUE = "#3D61BE"
GRAY = "#7C8998"

st.set_page_config(page_title="Stock Price Lab", page_icon="📈", layout="wide")


@st.cache_data(ttl=900, max_entries=96, show_spinner=False)
def cached_closes(symbol: str, period: str) -> pd.Series:
    return fetch_closes(symbol, period)


@st.cache_data(max_entries=48, show_spinner=False)
def cached_forecast(closes: pd.Series, horizon: int, model_name: str) -> ForecastResult:
    return analyze(closes, horizon, model_name)


def money(value: float, currency: str) -> str:
    prefix = "₹" if currency == "INR" else "$"
    return f"{prefix}{value:,.2f}"


def series_chart(traces, currency: str, *, show_legend: bool = False) -> go.Figure:
    fig = go.Figure(traces)
    fig.update_layout(
        height=340,
        margin=dict(l=0, r=12, t=28, b=0),
        hovermode="x unified",
        showlegend=show_legend,
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"),
        yaxis=dict(tickprefix="₹" if currency == "INR" else "$", tickformat=",.2f"),
    )
    return fig


def plot(fig: go.Figure, key: str):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def table(frame: pd.DataFrame, filename: str, currency: str):
    columns = {
        name: st.column_config.NumberColumn(format="%.2f", help=currency)
        for name in frame.select_dtypes("number").columns
        if name != "Session"
    }
    st.dataframe(frame, hide_index=True, width="stretch", column_config=columns)
    st.download_button(
        "Download CSV",
        frame.to_csv(index=False, float_format="%.4f"),
        file_name=filename,
        mime="text/csv",
        key=filename,
    )


def select_stock():
    group = st.selectbox("Market", ["India · NSE", "US · Nasdaq", CUSTOM])
    if group == CUSTOM:
        exchange = st.selectbox("Exchange for a ticker without a suffix", ["NSE", "BSE"])
        with st.form("custom_ticker", border=False):
            value = st.text_input("Indian ticker", placeholder="WIPRO or TCS.BO")
            submitted = st.form_submit_button("Use ticker", width="stretch")
        if not submitted and "custom_symbol" not in st.session_state:
            return None
        if submitted:
            try:
                st.session_state["custom_symbol"] = indian_symbol(value, exchange)
            except ValueError as exc:
                st.session_state.pop("custom_symbol", None)
                st.error(str(exc))
                return None
        symbol = st.session_state["custom_symbol"]
        return INDIAN_STOCKS.get(symbol, symbol), symbol

    stocks = INDIAN_STOCKS if group == "India · NSE" else US_STOCKS
    symbol = st.selectbox(
        "Company",
        stocks,
        format_func=lambda code: f"{stocks[code]} · {code.removesuffix('.NS')}",
    )
    return stocks[symbol], symbol


def set_source(source: str):
    st.session_state["source"] = source


def overview(closes: pd.Series, currency: str, slug: str):
    st.subheader("Price history")
    fig = series_chart(
        [
            go.Scatter(
                x=closes.index,
                y=closes,
                mode="lines",
                name="Close",
                line=dict(color=GREEN, width=2.5),
                fill="tozeroy",
                fillcolor="rgba(8, 121, 103, .07)",
                hovertemplate="%{y:,.2f}<extra></extra>",
            )
        ],
        currency,
    )
    fig.update_yaxes(range=[closes.min() * 0.97, closes.max() * 1.03])
    fig.update_xaxes(
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(step="all", label="All"),
            ]
        )
    )
    plot(fig, "history")
    with st.expander("View daily closes"):
        table(closes.sort_index(ascending=False).reset_index(), f"{slug}-history.csv", currency)


def forecast_view(result: ForecastResult, closes: pd.Series, currency: str, slug: str):
    st.subheader("Forecast by trading session")
    st.caption("Session 0 is the latest close. Each following step is one trading session.")
    last_close = float(closes.iloc[-1])
    x = [0, *result.outlook.index]
    y = [last_close, *result.outlook["Projected close"]]
    baseline = go.Scatter(
        x=x, y=[last_close] * len(x), name="Last close baseline",
        mode="lines", line=dict(color=GRAY, dash="dot"),
    )
    forecast = go.Scatter(
        x=x, y=y, name="Projected close", mode="lines+markers",
        line=dict(color=GREEN, width=3),
    )
    fig = series_chart([baseline, forecast], currency, show_legend=True)
    fig.update_xaxes(title_text="Trading sessions ahead", dtick=1)
    plot(fig, "forecast")
    table(result.outlook.reset_index(), f"{slug}-forecast.csv", currency)


def backtest_view(result: ForecastResult, horizon: int, currency: str, slug: str):
    st.subheader("Forecast accuracy on held-out prices")
    count = len(result.backtest)
    st.caption(
        f"{count} forecasts, each {horizon} session(s) ahead. The model was trained on the "
        "oldest 80% of prices. The baseline uses the last close known at each forecast origin."
    )
    columns = st.columns(3)
    columns[0].metric("Model MAE", money(result.model_mae, currency), border=True)
    columns[1].metric("Baseline MAE", money(result.baseline_mae, currency), border=True)
    columns[2].metric("Model RMSE", money(result.model_rmse, currency), border=True)
    actual = go.Scatter(
        x=result.backtest.index, y=result.backtest["Actual close"], mode="lines",
        name="Actual close", line=dict(color=GREEN, width=2.5),
    )
    predicted = go.Scatter(
        x=result.backtest.index, y=result.backtest["Model"], mode="lines",
        name="Model", line=dict(color=BLUE, width=2),
    )
    baseline = go.Scatter(
        x=result.backtest.index, y=result.backtest["Previous close baseline"], mode="lines",
        name="Previous close baseline", line=dict(color=GRAY, dash="dot"),
    )
    plot(series_chart([actual, predicted, baseline], currency, show_legend=True), "backtest")
    with st.expander("View backtest data"):
        table(result.backtest.sort_index(ascending=False).reset_index(), f"{slug}-backtest.csv", currency)
    st.caption("MAE is mean absolute error. RMSE gives larger misses more weight. Lower is better.")


def main():
    with st.sidebar:
        st.header("Settings")
        source = st.selectbox("Data source", [YAHOO, UPLOAD, DEMO], key="source")
        if source == YAHOO:
            stock = select_stock()
            period = PERIODS[st.selectbox("Price history", list(PERIODS), index=1)]
            if stock is not None and st.button("Refresh prices", width="stretch"):
                cached_closes.clear(stock[1], period)
        elif source == UPLOAD:
            file = st.file_uploader("Daily close CSV", type="csv", help="Columns: Date, Close")
            currency = st.selectbox("Currency", ["INR", "USD"])
        st.divider()
        horizon = st.select_slider("Forecast sessions", options=HORIZONS, value=5)
        models = [RIDGE, LSTM] if lstm_available() else [RIDGE]
        model_name = st.selectbox(
            "Model",
            models,
            help="Ridge is included. The README explains how to enable the optional LSTM.",
        )

    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; }
        [data-testid="stHorizontalBlock"] [data-testid="stMetric"] { min-height: 8.4rem; }
        </style>
        """)
    st.title("Stock Price Lab")

    try:
        if source == YAHOO:
            if stock is None:
                st.info("Enter a ticker in Settings to load its daily closes.")
                return
            name, symbol = stock
            currency = stock_currency(symbol)
            with st.spinner(f"Loading {symbol}…"):
                closes = cached_closes(symbol, period)
            label = f"{symbol} · {currency} · Yahoo Finance daily closes"
        elif source == UPLOAD:
            if file is None:
                st.info("Upload a CSV with Date and Close columns from the sidebar.")
                return
            closes = csv_closes(file)
            name, symbol = "Uploaded prices", "uploaded"
            label = f"{currency} · Uploaded CSV"
        else:
            closes = demo_closes()
            name, symbol, currency = "Offline demo", "demo", "INR"
            label = "INR · Synthetic prices"
            st.info("This demo uses synthetic prices to illustrate the app.")
    except MarketDataError as exc:
        st.warning(str(exc))
        if source == YAHOO:
            actions = st.columns(2)
            actions[0].button("Use offline demo", on_click=set_source, args=(DEMO,))
            actions[1].button("Upload daily closes", on_click=set_source, args=(UPLOAD,))
        return

    st.header(name)
    st.caption(label)
    last_close = float(closes.iloc[-1])
    daily_change = None
    if len(closes) > 1:
        daily_change = f"{(last_close / closes.iloc[-2] - 1) * 100:+.2f}%"

    result = None
    if len(closes) >= MIN_CLOSES:
        with st.spinner(f"Running the {model_name} forecast…"):
            try:
                result = cached_forecast(closes, horizon, model_name)
            except (ImportError, ValueError, RuntimeError, OSError):
                LOG.exception("Could not run %s forecast for %s", model_name, symbol)
                st.warning(f"The {model_name} forecast could not run. See the project README for setup.")

    metrics = st.columns(3)
    metrics[0].metric("Latest daily close", money(last_close, currency), delta=daily_change, border=True)
    metrics[1].metric("Close date", closes.index[-1].strftime("%d %b %Y"), border=True)
    projected_close = money(float(result.outlook.iloc[-1, 0]), currency) if result else "—"
    metrics[2].metric(f"{horizon}-session projected close", projected_close, border=True)

    slug = symbol.lower()
    history_tab, forecast_tab, backtest_tab = st.tabs(["History", "Forecast", "Backtest"])
    with history_tab:
        overview(closes, currency, slug)

    if result is None:
        message = (
            f"Forecasts need {MIN_CLOSES} daily closes. Available: {len(closes)}."
            if len(closes) < MIN_CLOSES else "Forecast results are currently unavailable."
        )
        forecast_tab.info(message)
        backtest_tab.info(message)
        return
    with forecast_tab:
        forecast_view(result, closes, currency, slug)
    with backtest_tab:
        backtest_view(result, horizon, currency, slug)


if __name__ == "__main__":
    main()
