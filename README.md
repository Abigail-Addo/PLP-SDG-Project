# Forecasting CO2 Emissions — SDG 13

**Summary**
This project builds a supervised ML model to forecast annual country-level CO₂ emissions (metric tons per capita) using socio-demographic and energy-related features. The solution illustrates how forecasting can inform policy and target interventions for climate action (SDG 13).

**Approach**

- SDG: 13 (Climate Action)
- Problem: Forecast short-term national CO₂ emissions to identify high-risk trajectories
- ML techniques: data cleaning, feature engineering, time-aware train/test split, Random Forest Regression and Gradient Boosting, evaluation with MAE & RMSE, visualizations

**Requirements**

- Python 3.9+
- pandas, numpy, scikit-learn, matplotlib, seaborn, joblib

**How to run**

1. Clone the repo.
2. Place dataset CSV files into `/data/owid-co2-data.csv`. (Download csv file from here `https://github.com/owid/co2-data/blob/master/owid-co2-data.csv`)
3. Run: `python src/emission_forecast.py --data data/owid-co2-data.csv --output results/`

**Deliverables**

- Notebook: `notebooks/emission_forecast.ipynb`
- Script: `src/emission_forecast.py`
- 1-page article: `article/article.md`
- 5-slide deck: `presentation/elevator_deck.md`
- results/screenshots: `results/`
