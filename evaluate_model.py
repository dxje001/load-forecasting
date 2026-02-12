"""Evaluate model on September 2021 test period."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import torch

from database import init_database, session_scope, LoadData, WeatherData
from services import InferenceService
from utils import setup_logging, get_logger

setup_logging()
logger = get_logger("evaluation")


def calculate_mape(actual, predicted):
    """Calculate MAPE."""
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def calculate_mae(actual, predicted):
    """Calculate MAE."""
    return np.mean(np.abs(actual - predicted))


def calculate_rmse(actual, predicted):
    """Calculate RMSE."""
    return np.sqrt(np.mean((actual - predicted) ** 2))


def main():
    print("="*60)
    print("MODEL EVALUATION ON SEPTEMBER 2021")
    print("="*60)

    init_database()

    # Find the latest model
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    model_files = [f for f in os.listdir(models_dir) if f.startswith("model_") and f.endswith(".pt")]
    model_files.sort(reverse=True)

    if not model_files:
        print("ERROR: No model found!")
        return

    model_name = model_files[0]
    print(f"\nUsing model: {model_name}")

    # Load model
    service = InferenceService(models_dir=models_dir)
    service.load_model(model_name)

    # Define test period: September 2021
    test_start = datetime(2021, 9, 1)
    test_end = datetime(2021, 9, 7, 23, 59, 59)  # First week of September

    print(f"Test period: {test_start.date()} to {test_end.date()}")

    # Generate predictions
    print("\nGenerating predictions...")
    forecast_df = service.predict(test_start, num_days=7)

    print(f"Generated {len(forecast_df)} predictions")

    # Get actual values from database
    with session_scope() as session:
        actuals = session.query(LoadData).filter(
            LoadData.datetime >= test_start,
            LoadData.datetime <= test_end
        ).order_by(LoadData.datetime).all()

        actual_df = pd.DataFrame([{
            "datetime": r.datetime,
            "actual_load_mw": r.load_mw
        } for r in actuals])

    print(f"Found {len(actual_df)} actual values")

    # Merge predictions with actuals
    merged = pd.merge(
        forecast_df,
        actual_df,
        on="datetime",
        how="inner"
    )

    print(f"Matched {len(merged)} records")

    if len(merged) == 0:
        print("ERROR: No matching records found!")
        return

    actual = merged["actual_load_mw"].values
    predicted = merged["predicted_load_mw"].values

    # Calculate metrics
    mape = calculate_mape(actual, predicted)
    mae = calculate_mae(actual, predicted)
    rmse = calculate_rmse(actual, predicted)

    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"MAPE:  {mape:.2f}%")
    print(f"MAE:   {mae:.2f} MW")
    print(f"RMSE:  {rmse:.2f} MW")

    # Show sample predictions
    print("\n" + "-"*60)
    print("Sample Predictions (first 20 hours):")
    print("-"*60)
    print(f"{'DateTime':>20} | {'Actual':>10} | {'Predicted':>10} | {'Error %':>8}")
    print("-"*60)

    for i in range(min(20, len(merged))):
        row = merged.iloc[i]
        error_pct = abs(row["actual_load_mw"] - row["predicted_load_mw"]) / row["actual_load_mw"] * 100
        print(f"{str(row['datetime']):>20} | {row['actual_load_mw']:>10.1f} | {row['predicted_load_mw']:>10.1f} | {error_pct:>7.2f}%")

    # Daily MAPE breakdown
    print("\n" + "-"*60)
    print("Daily MAPE breakdown:")
    print("-"*60)

    merged["date"] = pd.to_datetime(merged["datetime"]).dt.date
    for date, group in merged.groupby("date"):
        daily_mape = calculate_mape(group["actual_load_mw"].values, group["predicted_load_mw"].values)
        print(f"  {date}: {daily_mape:.2f}%")

    # Export results
    results_file = os.path.join(os.path.dirname(__file__), "exports", f"evaluation_sept2021_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    os.makedirs(os.path.dirname(results_file), exist_ok=True)

    merged.to_csv(results_file, index=False)
    print(f"\nResults exported to: {results_file}")


if __name__ == "__main__":
    main()
