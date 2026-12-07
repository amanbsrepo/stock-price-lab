"""Stock symbols and daily prices, independent of the Streamlit interface."""

import re
from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

INDIAN_STOCKS = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel",
    "LT.NS": "Larsen & Toubro",
    "TATASTEEL.NS": "Tata Steel",
    "ITC.NS": "ITC",
    "M&M.NS": "Mahindra & Mahindra",
    "MARUTI.NS": "Maruti Suzuki",
    "SUNPHARMA.NS": "Sun Pharma",
    "BAJFINANCE.NS": "Bajaj Finance",
    "BEL.NS": "Bharat Electronics",
    "ETERNAL.NS": "Eternal (Zomato)",
}
US_STOCKS = {"AAPL": "Apple", "TSLA": "Tesla"}


class MarketDataError(Exception):
    """Daily history is unavailable or unusable."""


def indian_symbol(value: str, exchange: str) -> str:
    """Accept a bare Indian symbol or one with a Yahoo exchange suffix."""
    symbol = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9&_-]{0,29}(?:\.(?:NS|BO))?", symbol):
        raise ValueError("Enter a ticker such as WIPRO, M&M.NS or TCS.BO.")
    if "." in symbol:
        return symbol
    suffix = {"NSE": "NS", "BSE": "BO"}[exchange]
    return f"{symbol}.{suffix}"


def stock_currency(symbol: str) -> str:
    return "INR" if symbol.endswith((".NS", ".BO")) else "USD"


def clean_closes(frame: pd.DataFrame) -> pd.Series:
    if frame.empty or "Close" not in frame:
        raise MarketDataError("No daily closes were returned for this symbol.")
    dates = pd.DatetimeIndex(pd.to_datetime(frame.index, errors="coerce"))
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    values = pd.to_numeric(frame["Close"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    closes = pd.Series(values, index=dates.normalize(), name="Close")
    closes = closes.loc[closes.index.notna() & np.isfinite(closes) & (closes > 0)]
    closes = closes.loc[~closes.index.duplicated(keep="last")].sort_index()
    if closes.empty:
        raise MarketDataError("No valid daily closes were returned for this symbol.")
    return closes.rename_axis("Date")


def fetch_closes(symbol: str, period: str, now: datetime | None = None) -> pd.Series:
    is_indian = stock_currency(symbol) == "INR"
    zone = ZoneInfo("Asia/Kolkata" if is_indian else "America/New_York")
    local_now = datetime.now(zone) if now is None else now.astimezone(zone)
    today = pd.Timestamp(local_now.date())

    try:
        frame = yf.Ticker(symbol).history(
            period=period,
            interval="1d",
            auto_adjust=False,
            actions=False,
            timeout=10,
            raise_errors=True,
        )
    except Exception as exc:
        raise MarketDataError(
            f"Yahoo Finance could not load {symbol}. Check the symbol or try again shortly."
        ) from exc

    closes = clean_closes(frame)
    # Give the provider time to publish the close after the regular session.
    publish_after = time(16, 15) if is_indian else time(16, 20)
    cutoff = today if local_now.time() >= publish_after else today - pd.Timedelta(days=1)
    closes = closes.loc[:cutoff]
    if closes.empty:
        raise MarketDataError("The provider returned no completed daily closes.")
    return closes


def csv_closes(file) -> pd.Series:
    """Read a Date,Close CSV without guessing dates or mixing currencies."""
    try:
        frame = pd.read_csv(file, usecols=["Date", "Close"])
    except (ValueError, OSError) as exc:
        raise MarketDataError("Upload a CSV with Date and Close columns.") from exc
    dates = pd.to_datetime(frame.pop("Date"), format="%Y-%m-%d", errors="coerce")
    today = pd.Timestamp(datetime.now(ZoneInfo("Asia/Kolkata")).date())
    if dates.isna().any() or (dates > today).any():
        raise MarketDataError("Use dates in YYYY-MM-DD format through today.")
    return clean_closes(frame.set_index(dates))


def demo_closes() -> pd.Series:
    """Reproducible, synthetic INR data for exploring the app offline."""
    dates = pd.bdate_range(end="2025-12-31", periods=496, name="Date")
    rng = np.random.default_rng(73)
    drift = 0.00045 + 0.0018 * np.sin(np.arange(len(dates)) / 31)
    values = 900 * np.exp(np.cumsum(drift + rng.normal(0, 0.008, len(dates))))
    return pd.Series(values, index=dates, name="Close")
