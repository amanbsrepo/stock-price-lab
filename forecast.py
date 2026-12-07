"""Fit and evaluate a single stock's forecast in chronological order."""

from dataclasses import dataclass
from importlib.util import find_spec
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOOKBACK = 20
MIN_CLOSES = 100
HORIZONS = (1, 5, 10)
RIDGE = "Ridge"
LSTM = "LSTM"


class ReturnModel(Protocol):
    def predict(self, windows: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ForecastResult:
    outlook: pd.DataFrame
    backtest: pd.DataFrame
    model_mae: float
    model_rmse: float
    baseline_mae: float


def lstm_available() -> bool:
    return find_spec("tensorflow") is not None


class LSTMReturns:
    def __init__(self, windows: np.ndarray, targets: np.ndarray):
        from tensorflow import keras

        self.scaler = StandardScaler().fit(targets.reshape(-1, 1))
        scaled_windows = self._scale_windows(windows)
        scaled_targets = self.scaler.transform(targets.reshape(-1, 1)).astype("float32")

        self.model = keras.Sequential([
            keras.Input(shape=(LOOKBACK, 1)),
            keras.layers.LSTM(
                24,
                kernel_initializer=keras.initializers.GlorotUniform(seed=11),
                recurrent_initializer=keras.initializers.Orthogonal(seed=12),
            ),
            keras.layers.Dense(1, kernel_initializer=keras.initializers.GlorotUniform(seed=13)),
        ])
        self.model.compile(optimizer="adam", loss="mse")
        self.model.fit(
            scaled_windows, scaled_targets, batch_size=32, epochs=15, shuffle=False, verbose=0
        )

    def _scale_windows(self, windows: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(windows.reshape(-1, 1))
        return scaled.reshape(-1, LOOKBACK, 1).astype("float32")

    def predict(self, windows: np.ndarray) -> np.ndarray:
        predicted = self.model(self._scale_windows(windows), training=False).numpy()
        return self.scaler.inverse_transform(predicted).ravel()


def fit_model(returns: np.ndarray, model_name: str) -> ReturnModel:
    windows = np.lib.stride_tricks.sliding_window_view(returns, LOOKBACK + 1)
    features, targets = windows[:, :-1], windows[:, -1]
    if model_name == LSTM:
        return LSTMReturns(features, targets)
    return make_pipeline(StandardScaler(), Ridge(alpha=25.0)).fit(features, targets)


def project_paths(model: ReturnModel, windows: np.ndarray, horizon: int) -> np.ndarray:
    """Return cumulative log returns for each origin and session."""
    forecasts = np.empty((len(windows), horizon))
    for step in range(horizon):
        next_returns = model.predict(windows)
        forecasts[:, step] = next_returns
        windows = np.column_stack((windows[:, 1:], next_returns))
    return np.cumsum(forecasts, axis=1)


def analyze(closes: pd.Series, horizon: int, model_name: str) -> ForecastResult:
    if len(closes) < MIN_CLOSES:
        raise ValueError(f"Need at least {MIN_CLOSES} completed daily closes.")
    if horizon not in HORIZONS or model_name not in (RIDGE, LSTM):
        raise ValueError("Choose a supported forecast horizon and model.")

    # The model and scaler used for scoring only see the oldest 80% of prices.
    prices = closes.to_numpy(dtype=float)
    returns = np.diff(np.log(prices))
    train_size = int(len(prices) * 0.8)
    backtest_model = fit_model(returns[:train_size - 1], model_name)

    # Each origin can use actual closes through that origin. All targets
    # after the origin are projected recursively, just as in the final forecast.
    origins = np.arange(train_size - 1, len(prices) - horizon)
    windows = np.lib.stride_tricks.sliding_window_view(returns, LOOKBACK)
    origin_windows = windows[origins - LOOKBACK]
    projected = project_paths(backtest_model, origin_windows, horizon)
    predicted = prices[origins] * np.exp(projected[:, -1])
    targets = origins + horizon
    baseline = prices[origins]
    actual = prices[targets]
    backtest = pd.DataFrame(
        {"Actual close": actual, "Model": predicted, "Previous close baseline": baseline},
        index=closes.index[targets],
    )

    latest_model = fit_model(returns, model_name)
    future_returns = project_paths(latest_model, returns[-LOOKBACK:][None, :], horizon)[0]
    outlook = pd.DataFrame(
        {"Projected close": prices[-1] * np.exp(future_returns)},
        index=pd.RangeIndex(1, horizon + 1, name="Session"),
    )

    return ForecastResult(
        outlook=outlook,
        backtest=backtest,
        model_mae=float(np.mean(np.abs(predicted - actual))),
        model_rmse=float(np.sqrt(np.mean((predicted - actual) ** 2))),
        baseline_mae=float(np.mean(np.abs(baseline - actual))),
    )
