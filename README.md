# Texas State Enrollment Forecasting & Trend Analysis

A companion project to [txst-institutional-analytics](https://github.com/TejaswiYadala5/txst-institutional-analytics),
built to demonstrate the **Senior Data Analyst** posting's (#2026635, Office of the Associate
Provost, Academic Affairs, Texas State University) required qualification: *"develops analytical
models, forecasts, and trend analyses... to support strategic planning and university decision
making."*

**Every number in this project is real.** Unlike the companion retention project (which uses a
synthetic student-level dataset calibrated to real published rates), this project uses Texas
State's own **121 years of official Fall headcount data (1903-2023)**, published by the Data,
Analytics & Institutional Research (DAIR) office, sourced from the Registrar's Fourth Class Day
Report and the Texas Higher Education Coordinating Board's CBM001/C1 report. No synthetic data
of any kind is used here.

## What this demonstrates

| Required qualification | Where |
|---|---|
| Developed analytical models, forecasts, and trend analyses to support strategic planning | `src/forecast.py`, `src/trend_analysis.py` |
| Model validation and interpretation for non-technical audiences | Three models backtested head-to-head (`results/chart_backtest_comparison.png`); plain-language findings in `results/strategic_planning_brief.md` |
| Communicate analytical findings to non-technical audiences | `results/strategic_planning_brief.md` — a one-page brief with a "Strategic Planning Implications" section, no statistics jargon |
| Translating statistical uncertainty into practical decision guidance | The forecast ships with 95% confidence intervals, and the brief explicitly discusses what it means that the real 2024 figure fell outside them |

## The headline result: a real out-of-sample validation

The forecasting models below were fit and backtested using enrollment data through **2023**.
After building the forecast, Texas State's newsroom published the **official Fall 2024**
enrollment: **40,678 students** — a new institutional record
([source](https://news.txst.edu/inside-txst/2024/fall-enrollment/fact-sheet.html)). That number
was never seen by any model in this repo. Comparing the forecast's first-year prediction against
it is a genuine holdout test, not a backtest on data the model could have learned from:

- **Predicted 2024:** 39,112
- **Actual 2024 (official):** 40,678
- **Error:** 3.85% — and the actual figure landed just outside the model's 95% confidence
  interval on the high side.

That's reported as a finding, not hidden: actual 2024 growth outpaced what a century of
historical trend would predict, which is itself a decision-relevant signal for capacity planning
(see `results/strategic_planning_brief.md` for the full discussion).

![History and forecast](docs/assets/chart_history_and_forecast.png)

## Method

1. **`src/forecast.py`** — three candidate models are backtested on the 10 most recent *known*
   years (2014-2023):
   - **Holt linear trend** (exponential smoothing) — winner, 4.5% backtest MAPE
   - **ARIMA(2,1,1)** — 6.7% backtest MAPE
   - **Gradient-boosted trees** on lag/rolling features — 29.2% backtest MAPE (tree models can't
     extrapolate a trend past the range of values they were trained on, which is exactly what a
     forward enrollment forecast requires — a real model-selection lesson, not just a leaderboard)

   The winning model (lowest backtest MAPE) is then refit on the full 1903-2023 series and used
   to forecast 2024-2028 with 95% confidence intervals.

2. **`src/trend_analysis.py`** — decade-over-decade CAGR, four labeled inflection points (the
   1946 G.I. Bill surge, the 1960s-70s growth run, resilience through the 2008 recession, and the
   COVID-era plateau/recovery), and the strategic planning brief.

3. **`src/make_charts.py`** — renders all four charts in `results/`.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 -m src.forecast          # backtest + forecast -> results/backtest_results.json, forecast_2024_2028.csv
python3 -m src.trend_analysis    # decade growth + brief -> results/decade_growth.csv, strategic_planning_brief.md
python3 -m src.make_charts       # charts -> results/chart_*.png
```

## Data source

`data/enrollment_history.csv` is transcribed directly from Texas State's own published
["Enrollment History by Year and Semester"](https://docs.gato.txst.edu/170259/Enrollment%20History.pdf)
report (Data, Analytics & Institutional Research office), covering Fall and Spring headcounts
from 1903-04 through 2023-24.
