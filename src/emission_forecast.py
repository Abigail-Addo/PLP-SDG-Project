import argparse
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt


def load_data(path):
    print("📂 Loading data...")
    df = pd.read_csv(path)
    required = ['year', 'country', 'co2_per_capita']
    for r in required:
        if r not in df.columns:
            raise ValueError(f"Missing required column: {r}")
    print(f"✅ Data loaded successfully. Shape: {df.shape}")
    return df


def feature_engineering(df):
    print("🧩 Performing feature engineering...")

    # Sort
    df = df.sort_values(['country', 'year']).reset_index(drop=True)
    
    # Lag features: previous year CO2
    df['co2_lag1'] = df.groupby('country')['co2_per_capita'].shift(1)
    df['co2_lag2'] = df.groupby('country')['co2_per_capita'].shift(2)
    
    # Rolling mean
    df['co2_roll3'] = (
        df.groupby('country')['co2_per_capita']
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    
    # Fill numeric columns (fix for pandas >=2.2)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[num_cols] = (
        df.groupby('country', group_keys=False)[num_cols]
        .apply(lambda g: g.ffill().bfill())
        .to_numpy()
    )

    # Drop rows without lag
    df = df.dropna(subset=['co2_lag1'])
    print(f"✅ Feature engineering complete. Shape: {df.shape}")
    return df


def train_and_evaluate(df, output_dir):
    print("🚀 Training models...")

    # Feature columns
    features = [
        'co2_lag1', 'co2_lag2', 'co2_roll3',
        'gdp_per_capita', 'energy_consumption_per_capita',
        'pct_renewables', 'urban_pct'
    ]

    # Ensure all required features exist
    for f in features:
        if f not in df.columns:
            df[f] = 0.0

    X = df[features].fillna(0)
    y = df['co2_per_capita']

    # Time split (use 80% earliest years for training)
    split_year = int(df['year'].quantile(0.8))
    train_mask = df['year'] <= split_year
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]

    models = {
        'LinearRegression': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=200, random_state=42)
    }

    results = {}
    os.makedirs(output_dir, exist_ok=True)

    # Train and evaluate
    for name, model in models.items():
        print(f"🔧 Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)

        # Safe RMSE computation (works on all sklearn versions)
        try:
            rmse = mean_squared_error(y_test, preds, squared=False)
        except TypeError:
            rmse = np.sqrt(mean_squared_error(y_test, preds))

        r2 = r2_score(y_test, preds)
        results[name] = {'mae': mae, 'rmse': rmse, 'r2': r2}
        joblib.dump(model, os.path.join(output_dir, f"{name}.joblib"))
        print(f"✅ {name} done — MAE: {mae:.3f}, RMSE: {rmse:.3f}, R²: {r2:.3f}")

    # Save metrics
    res_df = pd.DataFrame(results).T
    res_df.to_csv(os.path.join(output_dir, 'metrics.csv'))
    print("📊 Metrics saved to metrics.csv")

    # Plot: True vs Pred for best model
    best = res_df['mae'].idxmin()
    best_model = joblib.load(os.path.join(output_dir, f"{best}.joblib"))
    best_preds = best_model.predict(X_test)

    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, best_preds, alpha=0.5)
    plt.xlabel('True CO2 per capita')
    plt.ylabel('Predicted CO2 per capita')
    plt.title(f'True vs Predicted — {best}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'true_vs_pred.png'))
    print(f"📈 Saved prediction plot as true_vs_pred.png")

    print("\n✅ All models trained successfully.\n")
    print(res_df)
    return res_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CO₂ Emission Forecasting Tool")
    parser.add_argument('--data', required=True, help="Path to the input CSV file")
    parser.add_argument('--output', default='results', help="Directory to save model outputs")
    args = parser.parse_args()

    df = load_data(args.data)
    df_fe = feature_engineering(df)
    res = train_and_evaluate(df_fe, args.output)
