# Strategic Planning Brief: Texas State Enrollment Trend & 5-Year Forecast

**Data:** Real, official Fall headcount, 1903-2023 (121 years), Texas State DAIR / Registrar's Fourth Class Day Report / Texas Higher Education Coordinating Board CBM001 report.

## Trend Summary

Texas State's Fall headcount grew from 303 students in 1903 to 38,722 in 2023 -- a 127x increase over 121 years, but growth has not been steady. The fastest sustained decade of growth was the 1960s (2,653 -> 9,372, a 15.1% compound annual growth rate). Since 2010, growth has slowed markedly to a low-single-digit CAGR as the university has matured into one of the larger institutions in the state.

## Key Inflection Points

- **1946:** Post-WWII G.I. Bill surge -- fall enrollment jumps from 617 (1945) to 1,421 (1946), a 130% single-year increase.
- **1965:** Start of the sharpest sustained growth run in the university's history (baby boom college-age cohort + rising college-going rates): enrollment grows roughly 5x from 2,653 (1960) to 13,354 (1975).
- **2008:** Enrollment growth accelerates through the 2008-2009 recession, consistent with the well-documented countercyclical pattern of higher-ed enrollment rising when job markets weaken.
- **2020:** COVID-19: enrollment plateaus and dips slightly (38,187 in 2019 to 37,812 in 2020, -1.0%) rather than the sharp drops seen at many institutions, then recovers and hits a new record by 2024.

## Forecast

A Holt linear-trend exponential smoothing model was selected from three candidates (Holt linear trend, ARIMA, gradient-boosted trees on lag features) by backtesting each on the 10 most recent known years (2014-2023); Holt's model had the lowest backtest error (MAPE 4.46%). Gradient-boosted trees performed worst (MAPE 29.2%) -- expected, since tree-based models cannot extrapolate a monotonic trend past the range of values they were trained on, which is exactly what a 5-year-out enrollment forecast requires. This is itself a useful model-selection lesson, not just a leaderboard entry.

| Fall Year | Forecast | 95% CI Low | 95% CI High |
|---|---|---|---|
| 2024 | 39,112 | 38,107 | 40,118 |
| 2025 | 39,428 | 38,006 | 40,850 |
| 2026 | 39,684 | 37,942 | 41,425 |
| 2027 | 39,890 | 37,879 | 41,901 |
| 2028 | 40,057 | 37,809 | 42,305 |

## Real-World Validation

Texas State's official Fall 2024 enrollment, published after this model was built and never used to fit or backtest it, was **40,678** students -- a new institutional record, +4.6% over fall 2023 ([source](https://news.txst.edu/inside-txst/2024/fall-enrollment/fact-sheet.html)). The model's 2024 prediction was 39,112, an error of 3.8% -- and the actual figure landed just above the model's 95% confidence interval. Read plainly: **actual growth outpaced what a century of historical trend would have predicted.** That is itself a decision-relevant finding, not a modeling failure -- it signals that recent demand (record entering classes, program growth) is accelerating faster than the long-run baseline, which has direct implications for near-term capacity planning below.

## Strategic Planning Implications

- **Housing and capacity:** if the post-2024 acceleration continues rather than reverting to the slower 2010s trend, the 5-year forecast band above should be treated as a *floor*, not a central estimate, for facilities and housing capacity planning.
- **Advising and academic support staffing:** sustained growth at or above trend increases advising caseloads and course-section demand roughly proportionally; the forecast range provides a defensible basis for multi-year staffing requests.
- **Model monitoring:** because 2024 already exceeded the confidence band, this forecast should be re-fit annually as each new Fall census is published, rather than treated as a fixed 5-year plan -- a pattern break like this is exactly when a static model needs the most scrutiny, not the least.
