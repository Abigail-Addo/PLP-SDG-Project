import pandas as pd
import os

# ------------------------
# 0️⃣ Ensure data folder exists
# ------------------------
os.makedirs('data', exist_ok=True)

# ------------------------
# 1️⃣ File paths (update if needed)
# ------------------------
co2_path = 'owid-co2-data.csv'
gdp_path = 'Metadata_Country_API_NY.GDP.PCAP.CD_DS2_en_csv_v2_24794.csv'
population_path = 'Metadata_Country_API_SP.POP.TOTL_DS2_en_csv_v2_23043.csv'
energy_path = 'owid-energy-data.csv'
urban_path = 'urban-and-rural-population.csv'

# ------------------------
# Helper functions
# ------------------------
def detect_country_column(df):
    for col in df.columns:
        if 'country' in col.lower() or 'name' in col.lower():
            return col
    raise ValueError("No country column found")

def detect_code_column(df):
    for col in df.columns:
        if 'code' in col.lower():
            return col
    return None

def melt_wide_to_long(df, value_name):
    """Melt wide format to long, keep only numeric years."""
    country_col = detect_country_column(df)
    code_col = detect_code_column(df)
    id_vars = [country_col] + ([code_col] if code_col else [])
    df_long = df.melt(id_vars=id_vars, var_name='year', value_name=value_name)
    df_long = df_long[pd.to_numeric(df_long['year'], errors='coerce').notnull()]
    df_long.rename(columns={country_col: 'country'}, inplace=True)
    df_long['year'] = df_long['year'].astype(int)
    df_long[value_name] = pd.to_numeric(df_long[value_name], errors='coerce')
    return df_long

# ------------------------
# 2️⃣ Load and preprocess CO2 data
# ------------------------
co2 = pd.read_csv(co2_path)
co2 = co2[['country', 'year', 'co2_per_capita']]

# ------------------------
# 3️⃣ Load and preprocess GDP data
# ------------------------
gdp = pd.read_csv(gdp_path, skiprows=4)
gdp = melt_wide_to_long(gdp, 'gdp_per_capita')

# ------------------------
# 4️⃣ Load and preprocess Population data
# ------------------------
population = pd.read_csv(population_path, skiprows=4)
population = melt_wide_to_long(population, 'population')

# ------------------------
# 5️⃣ Load and preprocess Energy data
# ------------------------
energy = pd.read_csv(energy_path)

# Dynamic detection of energy & renewables columns
energy_col_candidates = [col for col in energy.columns if 'energy' in col.lower() and 'primary' in col.lower()]
renewables_col_candidates = [col for col in energy.columns if 'renewable' in col.lower()]

if not energy_col_candidates:
    raise ValueError("No energy consumption column found")
if not renewables_col_candidates:
    raise ValueError("No renewables column found")

energy_col = energy_col_candidates[0]
renewables_col = renewables_col_candidates[0]

energy = energy[['country', 'year', energy_col, renewables_col]]
energy.rename(columns={
    energy_col: 'energy_consumption_per_capita',
    renewables_col: 'pct_renewables'
}, inplace=True)

# ------------------------
# 6️⃣ Load and preprocess Urban population data
# ------------------------
urban = pd.read_csv(urban_path)
urban = urban[['country', 'year', 'urban_population_pct']]
urban.rename(columns={'urban_population_pct': 'urban_pct'}, inplace=True)

# ------------------------
# 7️⃣ Merge all datasets
# ------------------------
df = co2.merge(gdp, on=['country', 'year'], how='inner')
df = df.merge(population, on=['country', 'year'], how='inner')
df = df.merge(energy, on=['country', 'year'], how='inner')
df = df.merge(urban, on=['country', 'year'], how='inner')

# ------------------------
# 8️⃣ Handle missing numeric values
# ------------------------
df.fillna(df.mean(numeric_only=True), inplace=True)

# ------------------------
# 9️⃣ Save merged dataset
# ------------------------
output_path = 'data/owid-co2-data.csv'
df.to_csv(output_path, index=False)

print(f"✅ Merged dataset saved at {output_path}")
