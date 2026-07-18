"""Renders charts for the enrollment forecasting project (matplotlib, PNG)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from .forecast import load_series, ACTUAL_FALL_2024

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"
GREEN = "#008300"
RED = "#e34948"
VIOLET = "#4a3aa7"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": SECONDARY_INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.family": "sans-serif", "font.size": 11, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": True,
})


def chart_history_and_forecast():
    series = load_series()
    forecast_df = pd.read_csv(RESULTS_DIR / "forecast_2024_2028.csv")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(series.index, series.values, color=BLUE, linewidth=1.8, label="Actual Fall headcount (1903-2023)")
    ax.plot(forecast_df["fall_year"], forecast_df["forecast"], color=VIOLET, linewidth=2.2,
            linestyle="--", marker="o", markersize=4, label="Forecast (2024-2028)")
    ax.fill_between(forecast_df["fall_year"], forecast_df["ci_low"], forecast_df["ci_high"],
                     color=VIOLET, alpha=0.15, label="95% confidence interval")
    ax.scatter([2024], [ACTUAL_FALL_2024], color=RED, s=60, zorder=5, label="Actual Fall 2024 (official, real)")
    ax.annotate(f"{ACTUAL_FALL_2024:,}", (2024, ACTUAL_FALL_2024), textcoords="offset points",
                xytext=(8, 6), fontsize=9, color=RED)

    ax.set_title("Texas State University Fall Enrollment: 121-Year History & 5-Year Forecast",
                 loc="left", fontsize=13, fontweight="bold", color=INK)
    ax.set_ylabel("Fall headcount")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_history_and_forecast.png", dpi=160)
    plt.close(fig)


def chart_recent_zoom():
    series = load_series()
    recent = series[series.index >= 2000]
    forecast_df = pd.read_csv(RESULTS_DIR / "forecast_2024_2028.csv")

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(recent.index, recent.values, color=BLUE, linewidth=2.2, marker="o", markersize=3.5,
            label="Actual Fall headcount")
    ax.plot(forecast_df["fall_year"], forecast_df["forecast"], color=VIOLET, linewidth=2.2,
            linestyle="--", marker="o", markersize=4, label="Forecast")
    ax.fill_between(forecast_df["fall_year"], forecast_df["ci_low"], forecast_df["ci_high"],
                     color=VIOLET, alpha=0.15, label="95% CI")
    ax.scatter([2024], [ACTUAL_FALL_2024], color=RED, s=70, zorder=5, label="Actual Fall 2024 (official)")
    ax.annotate("record enrollment, above the 95% CI", (2024, ACTUAL_FALL_2024),
                textcoords="offset points", xytext=(-90, 14), fontsize=9, color=RED)

    ax.set_title("2000-2028: Recent Trend, Forecast, and the 2024 Surprise", loc="left",
                 fontsize=13, fontweight="bold", color=INK)
    ax.set_ylabel("Fall headcount")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_xlim(1999, 2029.5)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_recent_zoom.png", dpi=160)
    plt.close(fig)


def chart_decade_growth():
    decade_df = pd.read_csv(RESULTS_DIR / "decade_growth.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = [GREEN if v >= 0 else RED for v in decade_df["cagr_pct"]]
    ax.bar(decade_df["decade"].astype(str), decade_df["cagr_pct"] * 100, color=colors, width=0.65, zorder=3)
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_ylabel("Compound annual growth rate (%)")
    ax.set_title("Decade-by-Decade Enrollment Growth Rate", loc="left", fontsize=13,
                 fontweight="bold", color=INK)
    for i, v in enumerate(decade_df["cagr_pct"] * 100):
        ax.annotate(f"{v:.1f}%", (i, v), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_decade_growth.png", dpi=160)
    plt.close(fig)


def chart_backtest_comparison():
    backtest = json.loads((RESULTS_DIR / "backtest_results.json").read_text())
    results = backtest["results"]
    names = list(results.keys())
    mapes = [results[n]["mape"] * 100 for n in names]
    labels = {"holt_linear_trend": "Holt Linear Trend", "arima": "ARIMA",
              "gbrt_lag_features": "Gradient-Boosted\nTrees (lag features)"}
    colors = [GREEN if n == backtest["best_model"] else MUTED for n in names]

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    bars = ax.bar([labels[n] for n in names], mapes, color=colors, width=0.55, zorder=3)
    for bar, v in zip(bars, mapes):
        ax.annotate(f"{v:.1f}%", (bar.get_x() + bar.get_width() / 2, v), ha="center",
                    va="bottom", fontsize=9.5, color=INK)
    ax.set_ylabel("Backtest MAPE (10-year holdout, lower is better)")
    ax.set_title("Model Comparison: Backtest Accuracy", loc="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_backtest_comparison.png", dpi=160)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    chart_history_and_forecast()
    chart_recent_zoom()
    chart_decade_growth()
    chart_backtest_comparison()
    print(f"Wrote 4 charts to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
