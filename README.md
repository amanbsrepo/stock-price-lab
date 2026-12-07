# Stock Price Lab 📈
**[🔗 Live demo](https://stock-price-lab-fodmqmhuyzsh7utaaxxg7w.streamlit.app/)**

A small Streamlit app for exploring daily stock prices and testing a simple short-term price forecast (1, 5 or 10 trading sessions ahead) with a built-in backtest, so you can see how the forecast compares with a naive guess.

It is a **learning and experimentation project**. It is not a trading tool, and its forecasts are not financial advice.

## What it is

- A dashboard for daily closing prices of 16 popular Indian (NSE) stocks, such as Reliance, TCS, HDFC Bank, Infosys, SBI and Tata Steel, plus Apple and Tesla.
- Support for any other Indian ticker through **Custom Indian ticker** (for example `WIPRO.NS` or `TCS.BO`).
- A forecast of the closing price for the next 1, 5 or 10 trading sessions, using **Ridge regression** by default or an optional **LSTM** neural network.
- A **backtest** that trains on the oldest 80% of the history and scores the model on the newest 20%, against a "price stays the same" baseline. It reports MAE and RMSE.
- Three data sources: live data from Yahoo Finance, your own CSV file, or an offline demo with synthetic prices.
- CSV download for the price history, the forecast and the backtest.

## What it is not

- **Not financial advice**, and not a way to decide what to buy or sell.
- **Not a proven predictor.** Short-term stock moves are very noisy. The model only looks at the stock's last 20 daily price changes. It does not use news, company results, volume, indicators or the wider market. On real data it may not beat the baseline, which is why the backtest is part of the app.
- **Not a live or intraday tool.** It works with end-of-day closing prices only, and Yahoo Finance data can be delayed or occasionally unavailable.
- **Not a trading bot.** It does not connect to a broker or place orders.
- **Not a portfolio tracker** or multi-stock screener. It analyses one stock at a time.

## How the forecast works

1. Daily closes are converted to daily log returns (the percentage change from one close to the next).
2. The model learns to predict the next return from the previous 20 returns.
3. For a multi-session forecast, each predicted return is fed back in to predict the next one, and the returns are added up to get a projected price.
4. For the backtest, the model sees only the oldest 80% of the prices. Each forecast in the remaining 20% is compared with the actual close and with the baseline (the last close known at forecast time).

At least **100 valid daily closes** are needed to produce a forecast.

## Quick start

Requires Python 3.11 or 3.12.

**Mac or Linux**

```bash
git clone https://github.com/<your-username>/Stock-Price-Lab.git
cd Stock-Price-Lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Windows PowerShell**

```powershell
git clone https://github.com/<your-username>/Stock-Price-Lab.git
cd Stock-Price-Lab
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) if the browser does not open on its own. No internet or API key? Choose **Offline demo** under **Data source**.

The repo also has a dev container (`.devcontainer`), so it can be opened in GitHub Codespaces or VS Code Dev Containers.

## Your first forecast

1. In the **Settings** sidebar, set **Data source** to **Yahoo Finance**.
2. Set **Market** to **India · NSE** and **Company** to **Reliance Industries**.
3. Leave **Forecast sessions** at **5**. The forecast runs automatically.
4. Read the **5-session projected close** card. Open the **Forecast** tab for every session, and the **Backtest** tab to see how well the model did on past data.

## Settings

| Setting | What it does |
| --- | --- |
| **Data source** | **Yahoo Finance** loads daily closes (cached for up to 15 minutes; use **Refresh prices** to reload). **Upload CSV** uses your own file with `Date` (`YYYY-MM-DD`) and `Close` columns for one stock, plus a currency choice (INR or USD). **Offline demo** uses synthetic prices. |
| **Market / Company** | Pick from the built-in NSE list, Apple and Tesla, or enter a **Custom Indian ticker**. A bare symbol such as `WIPRO` needs an exchange (NSE or BSE). See [Yahoo exchange suffixes](https://in.help.yahoo.com/kb/finance/covered-exchanges-sln2310.html). |
| **Price history** | 1, 2 or 5 years of data. This affects both the chart and what the model learns from. |
| **Forecast sessions** | 1, 5 or 10 trading sessions ahead. Market holidays and weekends are not counted. |
| **Model** | **Ridge** (default) or **LSTM** (optional, slower, needs TensorFlow). |

## Reading the tabs

- **History**: actual daily closes, with a table you can download.
- **Forecast**: projected close for each upcoming session. Session 0 is the latest close.
- **Backtest**: model vs. actual vs. baseline on held-out prices. **MAE** is the average size of a miss, **RMSE** punishes large misses more. Lower is better. If the model's error is not clearly lower than the baseline's, the model is not adding much.

## Optional: enable the LSTM model

```bash
python -m pip install -r requirements-lstm.txt
```

Restart the app and choose **LSTM** under **Model**. This installs TensorFlow, which is large and slower to run.

## Project structure

```
Stock-Price-Lab/
├── app.py                  # Streamlit dashboard (UI, charts, tables)
├── market.py               # Stock lists, Yahoo Finance and CSV loading, data cleaning
├── forecast.py             # Ridge / LSTM models, forecasting and backtesting
├── tests/test_stock_lab.py # Unit tests
├── requirements.txt        # Core dependencies
├── requirements-lstm.txt   # Optional TensorFlow dependency
├── .streamlit/config.toml  # Theme settings
└── .devcontainer/          # Dev container for Codespaces / VS Code
```

Tech stack: Python, Streamlit, yfinance, pandas, NumPy, scikit-learn, Plotly (TensorFlow/Keras optional).

## Customise

- **Add a company permanently:** add an entry to `INDIAN_STOCKS` in [market.py](market.py), for example `"WIPRO.NS": "Wipro",`.
- **Run the tests:** `python -m unittest discover -s tests -v`

## Troubleshooting

- **`requirements.txt` could not be found.** Run the install command from the folder that contains `app.py`.
- **Yahoo Finance could not load the stock.** Check the ticker and its suffix, or switch to **Upload CSV** or **Offline demo**.
- **History shows but the forecast is blank.** At least 100 valid closes are needed. Choose a longer **Price history** or upload a longer CSV.
- **Today's close is missing.** The app waits until shortly after the market closes before showing same-day prices, and the data provider may publish them later.

## Disclaimer

This project is for education and experimentation only. Forecasts are statistical estimates based on past prices, and actual prices can differ a lot. Price data comes from Yahoo Finance through `yfinance` and may be delayed or inaccurate. Do not make investment decisions based on this app.