# Forecasting CO₂ Emissions to Support SDG 13 — Project Summary

## Problem addressed

Accurate short-term forecasts of national CO₂ emissions help policymakers prioritize mitigation actions and allocate resources effectively.  
Without timely forecasts, decision-making risks being **reactive** rather than **proactive** — delaying climate action and worsening outcomes.

## ML approach

We applied **supervised learning regression models** — including _Linear Regression_, _Random Forest_, and _Gradient Boosting_ — trained on country-level socio-economic and energy indicators to predict **CO₂ emissions per capita** for the following year.

## Data & preprocessing

Data were sourced from **Our World in Data** and **World Bank** datasets.  
Key preprocessing steps included:

- Creating lag features (previous years’ CO₂)
- Computing 3-year rolling averages
- Including socio-economic indicators like GDP per capita, energy consumption, and % renewables
- Applying a **time-aware train/test split** to prevent data leakage across years

## Results

The **Linear Regression** model achieved the strongest performance overall:

| Model             | MAE   | RMSE  | R²    |
| ----------------- | ----- | ----- | ----- |
| Linear Regression | 0.032 | 0.301 | 0.998 |
| Random Forest     | 0.063 | 0.754 | 0.739 |
| Gradient Boosting | 0.045 | 0.612 | 0.885 |

Visualizations (true vs predicted scatter plots and country-level time series) highlight model accuracy across diverse economies.

## Ethical reflection

Forecast reliability depends on the **quality and completeness** of emission records.  
Many developing nations face data lags or under-reporting, which can bias model outputs.  
Our approach emphasizes transparency — sharing model assumptions, reporting uncertainty ranges, and encouraging **human-in-the-loop validation** to ensure fairness and trustworthiness.

## Impact

By anticipating emission trends, governments can take **earlier, data-driven action**:

- Scale renewable energy projects
- Implement industrial emission audits
- Incentivize low-carbon technologies

This proactive use of forecasts supports **SDG 13 — Climate Action**, helping nations make measurable progress toward **net-zero goals**.
