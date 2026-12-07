import io
import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from forecast import HORIZONS, RIDGE, analyze
from market import MarketDataError, csv_closes, demo_closes, fetch_closes, indian_symbol


class MarketTests(unittest.TestCase):
    def test_indian_tickers_accept_valid_characters_and_preserve_suffix(self):
        self.assertEqual(indian_symbol(" m&m ", "NSE"), "M&M.NS")
        self.assertEqual(indian_symbol("500325.bo", "NSE"), "500325.BO")
        self.assertEqual(indian_symbol("500325", "BSE"), "500325.BO")
        with self.assertRaises(ValueError):
            indian_symbol("https://example.com", "NSE")

    def test_daily_history_filters_incomplete_session(self):
        india = ZoneInfo("Asia/Kolkata")
        daily = pd.DataFrame(
            {"Close": [100, 101]},
            index=pd.date_range("2025-10-08", periods=2, tz=india),
        )
        with patch("market.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = daily
            during = fetch_closes("TCS.NS", "1y", datetime(2025, 10, 9, 12, tzinfo=india))
            after = fetch_closes("TCS.NS", "1y", datetime(2025, 10, 9, 17, tzinfo=india))
        self.assertEqual(during.tolist(), [100])
        self.assertEqual(after.tolist(), [100, 101])

    def test_csv_sorts_and_drops_bad_closes(self):
        series = csv_closes(io.StringIO("Date,Close\n2025-01-03,101\n2025-01-02,100\n2025-01-01,-1"))
        self.assertEqual(series.tolist(), [100, 101])
        self.assertEqual(series.index[0], pd.Timestamp("2025-01-02"))
        with self.assertRaises(MarketDataError):
            csv_closes(io.StringIO("Date,Price\n2025-01-01,100"))


class ForecastTests(unittest.TestCase):
    def test_each_horizon_aligns_prices_and_baseline_with_actual_targets(self):
        closes = demo_closes()
        train_size = int(len(closes) * 0.8)
        for horizon in HORIZONS:
            with self.subTest(horizon=horizon):
                result = analyze(closes, horizon, RIDGE)
                np.testing.assert_array_equal(result.outlook.index, np.arange(1, horizon + 1))
                first_target = train_size + horizon - 1
                pd.testing.assert_index_equal(result.backtest.index, closes.index[first_target:])
                np.testing.assert_array_equal(
                    result.backtest["Previous close baseline"], closes.iloc[train_size - 1:-horizon]
                )
                np.testing.assert_array_equal(result.backtest["Actual close"], closes.iloc[first_target:])
                self.assertTrue(np.isfinite(result.outlook["Projected close"]).all())

    def test_future_prices_cannot_change_first_held_out_prediction(self):
        closes = demo_closes()
        changed = closes.copy()
        changed.iloc[int(len(closes) * 0.8):] *= 2
        original = analyze(closes, 5, RIDGE)
        updated = analyze(changed, 5, RIDGE)
        self.assertEqual(original.backtest["Model"].iloc[0], updated.backtest["Model"].iloc[0])
        self.assertNotEqual(original.backtest["Actual close"].iloc[0], updated.backtest["Actual close"].iloc[0])

    def test_short_history_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "100 completed daily closes"):
            analyze(demo_closes().iloc[:99], 1, RIDGE)


class AppTests(unittest.TestCase):
    def test_provider_failure_and_offline_recovery(self):
        with patch("market.fetch_closes", side_effect=MarketDataError("Provider unavailable")):
            app = AppTest.from_file("../app.py", default_timeout=25).run()
            self.assertEqual(app.warning[0].value, "Provider unavailable")
            demo_button = next(button for button in app.button if button.label == "Use offline demo")
            demo_button.click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="source").value, "Offline demo")
            self.assertEqual([tab.label for tab in app.tabs], ["History", "Forecast", "Backtest"])
            self.assertEqual(len(app.metric), 6)
            self.assertTrue(any("Synthetic" in caption.value for caption in app.caption))
            app.select_slider[0].set_value(10).run()
            self.assertEqual(app.metric[2].label, "10-session projected close")
            self.assertFalse(app.exception)

    def test_selected_nse_and_us_tickers_get_the_correct_currency(self):
        with patch("market.fetch_closes", return_value=demo_closes()) as fetch:
            app = AppTest.from_file("../app.py", default_timeout=25).run()
            fetch.assert_called_once_with("RELIANCE.NS", "2y")
            self.assertTrue(app.metric[0].value.startswith("₹"))
            market = next(box for box in app.selectbox if box.label == "Market")
            market.select("US · Nasdaq").run()
            self.assertFalse(app.exception)
            self.assertEqual(fetch.call_args.args, ("AAPL", "2y"))
            self.assertTrue(app.metric[0].value.startswith("$"))


if __name__ == "__main__":
    unittest.main()
