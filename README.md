# Stock Price Lab

Stock Price Lab is a Streamlit app that shows past stock prices and estimates the closing price 1, 5, or 10 trading sessions ahead. It includes 16 Indian stocks, such as Reliance Industries, TCS, HDFC Bank, Infosys, SBI, and Tata Steel. Apple and Tesla are available under **US · Nasdaq**.

## Find your first forecast

1. In the **Settings** sidebar, choose **Yahoo Finance** under **Data source**.
2. Choose **India · NSE** under **Market**, then pick **Reliance Industries** under **Company**.
3. Leave **Forecast sessions** at **5**. The app calculates the estimate automatically.
4. Look at the rightmost card, **5-session projected close**. It shows the model's estimate for the fifth trading session ahead. Open the **Forecast** tab below the cards to see an estimate for each session.

The **Latest daily close** card shows the last recorded closing price. **Close date** tells you when that price was recorded.

## What each setting does

### Data source

- **Yahoo Finance** loads daily closing prices for the selected stock. Use **Refresh prices** to ask Yahoo for the latest available data. The app otherwise reuses fetched data for up to 15 minutes.
- **Upload CSV** uses a file you provide. Include `Date` and `Close` columns for one stock, use dates like `2026-12-04`, and select the file's **Currency** (INR or USD). You can reuse a CSV exported from the **History** tab.
- **Offline demo** uses made-up prices so you can try the app without fetching market data.

### Market and company

- **India · NSE** shows the built-in Indian stock list. Search the **Company** dropdown by name or symbol.
- **US · Nasdaq** shows Apple and Tesla.
- **Custom Indian ticker** lets you look up another Indian stock. A ticker is the short code for a stock. Enter `WIPRO.NS` for Wipro on NSE or `TCS.BO` for TCS on BSE, then click **Use ticker**. If you enter a code without a suffix, such as `WIPRO`, choose **NSE** or **BSE** in the exchange dropdown. [Yahoo Finance exchange suffixes](https://in.help.yahoo.com/kb/finance/covered-exchanges-sln2310.html)

### Price history, forecast length, and model

- **Price history** loads up to **1 year**, **2 years**, or **5 years** of Yahoo Finance data. This changes both the history chart and the prices the model can learn from.
- **Forecast sessions** controls how far ahead to estimate. **1** means the next trading session, **5** means the fifth, and **10** means the tenth. Days when the market is closed do not count. If Friday is the latest close and the market opens on Monday, **Session 1** is Monday.
- **Model** selects how the estimate is made. **Ridge** is included by default. It uses the stock's last 20 daily price changes to estimate the next one. **LSTM** is an optional neural network that can take longer to run.

## Read the charts and tables

- **History** shows actual daily closing prices. Open **View daily closes** to see the table or download it.
- **Forecast** shows the estimated price for each upcoming session. **Session 0** is the latest close and is the starting point for the chart.
- **Backtest** uses past data to see how the model performed. It learns from the oldest 80% of prices and is evaluated on the remaining 20%. The **baseline** is a simple guess that the price stays at the last close known at the time. **MAE** shows the average size of a miss. **RMSE** gives more weight to larger misses. Lower errors are better.

All three tabs offer a **Download CSV** button. Forecasts are model estimates, and actual prices can differ.

## Run the app on your computer

Use Python 3.11 or 3.12. Open the `Stock-Price-Lab` folder in VS Code, then open its integrated terminal. Run the setup commands from the folder that contains `app.py` and `requirements.txt`.

**Mac or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) if the browser does not open automatically. Setup is a one-time step. To run the app again on Mac or Linux, activate `.venv` and run the last command. On Windows, run the last command directly.

### Common problems

- **`requirements.txt` could not be found.** Change into the `Stock-Price-Lab` folder and run the install command again.
- **Yahoo Finance could not load the stock.** Check the ticker and its exchange suffix. You can also switch to **Upload CSV** or **Offline demo**.
- **The history appears but the forecast is blank.** The model needs at least **100 valid daily closing prices**. Choose a longer **Price history** range or upload a CSV with more rows.
- **Today's closing price is missing.** Check the **Close date** card. The app waits until after the regular market close before showing same-day prices, and the provider may publish them later.

## Optional setup and code

- To enable **LSTM**, use the project environment to run `python -m pip install -r requirements-lstm.txt`. Restart the app and pick **LSTM** under **Model**.
- To add a company permanently, open [market.py](market.py) and add an entry to `INDIAN_STOCKS`, such as `"WIPRO.NS": "Wipro",`. The preset list draws from the [Nifty 50 constituents](https://www.niftyindices.com/docs/default-source/indices/nifty-50/nifty-50-whitepaper_2026.pdf#page=22).
- [app.py](app.py) builds the dashboard, [market.py](market.py) handles stock data, and [forecast.py](forecast.py) trains and tests the models.
- Run the project tests with `python -m unittest discover -s tests -v`.
