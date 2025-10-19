# dataset notes and source links

Data sources suggestions (free/open):

- World Bank: CO2 emissions (metric tons per capita) — https://data.worldbank.org
- Our World in Data: CO2 and energy use datasets — https://ourworldindata.org
- Kaggle: country-level emissions/time series datasets

Preprocess: merge country-level indicators (GDP per capita, population, energy consumption, % renewables) with CO2 per capita.
Save combined CSV as `data/emissions.csv`

Columns expected:

- year (int)
- country (str)
- co2_per_capita (float)
- gdp_per_capita (float)
- population (int)
- energy_consumption_per_capita (float)
- pct_renewables (float)
- urban_pct (float)
