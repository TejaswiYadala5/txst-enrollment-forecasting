"""
Fits three candidate forecasting models on Texas State University's real,
published Fall headcount series (1903-2023, source: Texas State DAIR /
Registrar's Fourth Class Day Report / Texas Higher Education Coordinating
Board CBM001 report), backtests each on the most recent 10 known years,
picks the best performer by backtest error, and produces a 5-year forward
forecast (2024-2028) with confidence intervals.

Models compared:
  1. Holt's linear trend exponential smoothing (classic, simple, robust
     baseline for a slow-moving institutional time series)
  2. SARIMA (statsmodels) -- the "S" is unused here (no strong seasonality
     in an annual series) but ARIMA's differencing handles the trend and
     regime shifts (GI Bill boom, 2008 recession bump, COVID plateau)
  3. Gradient-boosted trees on lag/rolling features (HistGradientBoosting)
     -- a non-linear model that can pick up on regime changes the linear
     models can't, using lag-1/lag-2/rolling-mean features
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.arima.model import ARIMA

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

BACKTEST_HOLDOUT_YEARS = 10
FORECAST_HORIZON = 5

# Real, official, out-of-sample ground truth: Texas State's own newsroom
# fact sheet (news.txst.edu/inside-txst/2024/fall-enrollment/fact-sheet.html)
# reports Fall 2024 enrollment of 40,678 -- a record, +4.6% over fall 2023.
# This year is NOT in enrollment_history.csv (which ends at fall 2023) and
# was not used to fit or backtest any model below, so comparing the
# forecast's first-year prediction against it is a genuine holdout check,
# not a backtest on data the model could have seen.
ACTUAL_FALL_2024 = 40678


def load_series() -> pd.Series:
    df = pd.read_csv(DATA_DIR / "enrollment_history.csv")
    s = pd.Series(df["fall_enrollment"].values, index=df["fall_year"].values, name="fall_enrollment")
    return s.astype(float)


def make_lag_features(series: pd.Series, max_lag: int = 3) -> pd.DataFrame:
    df = pd.DataFrame({"y": series})
    for lag in range(1, max_lag + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df["roll_mean_3"] = df["y"].shift(1).rolling(3).mean()
    df["year_idx"] = np.arange(len(df))
    return df.dropna()


def fit_holt(train: pd.Series, horizon: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Holt(train.values, damped_trend=True, initialization_method="estimated").fit()
    return model.forecast(horizon)


def fit_arima(train: pd.Series, horizon: int, order=(2, 1, 1)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(train.values, order=order).fit()
    fc = model.get_forecast(horizon)
    return fc.predicted_mean, fc.conf_int(alpha=0.05)


def fit_gbrt_recursive(train: pd.Series, horizon: int):
    feat = make_lag_features(train, max_lag=3)
    X = feat[["lag_1", "lag_2", "lag_3", "roll_mean_3", "year_idx"]]
    y = feat["y"]
    model = HistGradientBoostingRegressor(max_depth=3, random_state=42)
    model.fit(X, y)

    history = list(train.values)
    preds = []
    for step in range(horizon):
        lag_1, lag_2, lag_3 = history[-1], history[-2], history[-3]
        roll_mean_3 = np.mean(history[-3:])
        year_idx = len(history)
        x_next = pd.DataFrame([[lag_1, lag_2, lag_3, roll_mean_3, year_idx]],
                               columns=["lag_1", "lag_2", "lag_3", "roll_mean_3", "year_idx"])
        pred = model.predict(x_next)[0]
        preds.append(pred)
        history.append(pred)
    return np.array(preds)


def backtest():
    series = load_series()
    n = len(series)
    holdout = BACKTEST_HOLDOUT_YEARS
    train, test = series.iloc[: n - holdout], series.iloc[n - holdout:]

    holt_pred = fit_holt(train, holdout)
    arima_pred, _ = fit_arima(train, holdout)
    gbrt_pred = fit_gbrt_recursive(train, holdout)

    results = {}
    for name, pred in [("holt_linear_trend", holt_pred), ("arima", arima_pred), ("gbrt_lag_features", gbrt_pred)]:
        mape = mean_absolute_percentage_error(test.values, pred)
        rmse = np.sqrt(mean_squared_error(test.values, pred))
        results[name] = {"mape": float(mape), "rmse": float(rmse),
                          "predictions": pred.tolist(), "actual": test.values.tolist(),
                          "test_years": test.index.tolist()}
    return results, train, test


def forecast_future(best_model: str):
    series = load_series()
    horizon = FORECAST_HORIZON
    future_years = list(range(int(series.index[-1]) + 1, int(series.index[-1]) + 1 + horizon))

    if best_model == "arima":
        pred, ci = fit_arima(series, horizon)
        lo, hi = ci[:, 0], ci[:, 1]
    elif best_model == "holt_linear_trend":
        pred = fit_holt(series, horizon)
        resid_std = series.diff().std()
        lo = pred - 1.96 * resid_std * np.sqrt(np.arange(1, horizon + 1))
        hi = pred + 1.96 * resid_std * np.sqrt(np.arange(1, horizon + 1))
    else:
        pred = fit_gbrt_recursive(series, horizon)
        resid_std = series.diff().std()
        lo = pred - 1.96 * resid_std * np.sqrt(np.arange(1, horizon + 1))
        hi = pred + 1.96 * resid_std * np.sqrt(np.arange(1, horizon + 1))

    return pd.DataFrame({"fall_year": future_years, "forecast": pred, "ci_low": lo, "ci_high": hi})


if __name__ == "__main__":
    import json

    RESULTS_DIR.mkdir(exist_ok=True)
    results, train, test = backtest()
    for name, r in results.items():
        print(f"{name:20s} MAPE={r['mape']:.4f}  RMSE={r['rmse']:.1f}")

    best = min(results, key=lambda k: results[k]["mape"])
    print(f"\nBest model by backtest MAPE: {best}")

    future = forecast_future(best)
    print("\nForecast 2024-2028:")
    print(future.round(0))

    pred_2024 = float(future.iloc[0]["forecast"])
    holdout_error_pct = abs(pred_2024 - ACTUAL_FALL_2024) / ACTUAL_FALL_2024
    within_ci = future.iloc[0]["ci_low"] <= ACTUAL_FALL_2024 <= future.iloc[0]["ci_high"]
    print(f"\nReal-world holdout check: predicted 2024={pred_2024:.0f} vs actual official 2024={ACTUAL_FALL_2024} "
          f"(error={holdout_error_pct:.2%}, actual within 95% CI: {within_ci})")

    (RESULTS_DIR / "backtest_results.json").write_text(json.dumps({
        "holdout_years": BACKTEST_HOLDOUT_YEARS, "best_model": best, "results": results,
        "real_world_holdout_check": {
            "predicted_2024": pred_2024,
            "actual_2024_official": ACTUAL_FALL_2024,
            "source": "https://news.txst.edu/inside-txst/2024/fall-enrollment/fact-sheet.html",
            "error_pct": holdout_error_pct,
            "actual_within_95pct_ci": bool(within_ci),
        },
    }, indent=2))
    future.to_csv(RESULTS_DIR / "forecast_2024_2028.csv", index=False)
    print(f"\nWrote backtest_results.json and forecast_2024_2028.csv to {RESULTS_DIR}/")
