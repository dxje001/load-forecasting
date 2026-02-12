"""
Test script for weather-only model before defense.

Usage:
    python test_model.py                           # Test with sample from database
    python test_model.py path/to/weather.csv       # Test with weather CSV (Visual Crossing format)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import torch
import pickle
from datetime import datetime, timedelta

from database import init_database, session_scope
from database.models import LoadData, WeatherData


def load_model_and_preprocessor(model_name: str = None):
    """Load the trained model and preprocessor."""
    models_dir = os.path.join(os.path.dirname(__file__), "models")

    # Find best weather model if not specified
    if model_name is None:
        import glob
        # Look for weather_iter3 first (best), then others
        for pattern in ["model_weather_iter3_*.pt", "model_weather_iter2_*.pt", "model_weather_iter1_*.pt", "model_weather_*.pt"]:
            matches = glob.glob(os.path.join(models_dir, pattern))
            if matches:
                model_name = os.path.basename(sorted(matches)[-1])  # Latest
                break

    if model_name is None:
        raise FileNotFoundError("No weather model found in models directory")

    model_path = os.path.join(models_dir, model_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_name}")

    print(f"Loading model: {model_name}")

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

    # Get config
    config = checkpoint['config']
    input_size = checkpoint.get('input_size')
    feature_columns = checkpoint.get('feature_columns', [])

    print(f"  Input size: {input_size}")
    print(f"  Features: {len(feature_columns)}")
    print(f"  Sequence length: {config['sequence_length']}")

    # Create model
    from services.model import ImprovedLSTM
    model = ImprovedLSTM(
        input_size=input_size,
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=0,
        bidirectional=config.get('bidirectional', True)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load preprocessor
    preprocessor_name = model_name.replace('model_weather_', 'preprocessor_weather_').replace('.pt', '.pkl')
    preprocessor_path = os.path.join(models_dir, preprocessor_name)

    with open(preprocessor_path, 'rb') as f:
        preprocessor_data = pickle.load(f)

    return model, preprocessor_data, config, feature_columns


def parse_visual_crossing_csv(csv_path: str) -> pd.DataFrame:
    """
    Parse Visual Crossing weather CSV format.

    Expected columns: name, datetime, temp, feelslike, dew, humidity, precip,
                      precipprob, preciptype, snow, snowdepth, windgust, windspeed,
                      winddir, sealevelpressure, cloudcover, visibility, etc.
    """
    df = pd.read_csv(csv_path)

    # Rename columns to match model expectations
    column_mapping = {
        'sealevelpressure': 'pressure',
    }

    df = df.rename(columns=column_mapping)

    # Parse datetime
    df['datetime'] = pd.to_datetime(df['datetime'])

    # Ensure required columns exist
    required_cols = ['datetime', 'temp', 'feelslike', 'humidity', 'dew',
                     'windspeed', 'cloudcover', 'pressure']

    for col in required_cols:
        if col not in df.columns:
            print(f"Warning: Missing column '{col}', setting to 0")
            df[col] = 0

    # Handle missing values
    numeric_cols = ['temp', 'feelslike', 'humidity', 'dew', 'windspeed', 'cloudcover', 'pressure']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].ffill().bfill().fillna(0)

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all features needed by the model."""
    df = df.copy()

    # Calendar features
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    df['day_of_year'] = df['datetime'].dt.dayofyear
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_holiday'] = 0

    # Cyclical encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Time of day
    df['is_morning'] = ((df['hour'] >= 6) & (df['hour'] < 10)).astype(int)
    df['is_daytime'] = ((df['hour'] >= 10) & (df['hour'] < 18)).astype(int)
    df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)

    # Temperature features
    temp_col = 'feelslike' if 'feelslike' in df.columns else 'temp'
    if temp_col in df.columns:
        df['heating_degree'] = np.maximum(0, 18 - df[temp_col])
        df['cooling_degree'] = np.maximum(0, df[temp_col] - 24)

    return df


def predict(model, preprocessor_data, config, feature_columns, weather_df: pd.DataFrame) -> pd.DataFrame:
    """Generate predictions for weather data."""

    # Add features
    df = add_features(weather_df)

    # Get scalers
    feature_scaler = preprocessor_data['feature_scaler']
    target_scaler = preprocessor_data['target_scaler']

    # Prepare features
    available_cols = [c for c in feature_columns if c in df.columns]
    missing_cols = [c for c in feature_columns if c not in df.columns]

    if missing_cols:
        print(f"Warning: Missing columns will be set to 0: {missing_cols}")
        for col in missing_cols:
            df[col] = 0

    # Scale features
    X = df[feature_columns].values.astype(np.float32)
    X_scaled = feature_scaler.transform(X)

    # Create sequences and predict
    seq_len = config['sequence_length']
    predictions = []

    print(f"\nGenerating predictions (sequence length: {seq_len})...")

    for i in range(seq_len, len(X_scaled)):
        seq = X_scaled[i-seq_len:i]
        seq_tensor = torch.FloatTensor(seq).unsqueeze(0)

        with torch.no_grad():
            pred_scaled = model(seq_tensor).item()

        pred_mw = target_scaler.inverse_transform([[pred_scaled]])[0][0]
        predictions.append({
            'datetime': df['datetime'].iloc[i],
            'predicted_mw': pred_mw
        })

    return pd.DataFrame(predictions)


def test_with_database():
    """Test model using data from the database."""
    print("\n" + "="*60)
    print("TESTING WITH DATABASE DATA")
    print("="*60)

    init_database()

    # Load model
    model, preprocessor_data, config, feature_columns = load_model_and_preprocessor()

    # Get test period (August 2021 - validation period)
    test_start = datetime(2021, 8, 1)
    test_end = datetime(2021, 8, 7, 23, 59, 59)  # First week

    print(f"\nTest period: {test_start.date()} to {test_end.date()}")

    with session_scope() as session:
        # Get weather data
        weather_records = session.query(WeatherData).filter(
            WeatherData.datetime >= test_start - timedelta(hours=config['sequence_length']),
            WeatherData.datetime <= test_end
        ).order_by(WeatherData.datetime).all()

        weather_df = pd.DataFrame([{
            'datetime': r.datetime,
            'temp': r.temp,
            'feelslike': r.feelslike,
            'humidity': r.humidity,
            'dew': r.dew,
            'windspeed': r.windspeed,
            'cloudcover': r.cloudcover,
            'pressure': r.pressure
        } for r in weather_records])

        # Get actual load for comparison
        load_records = session.query(LoadData).filter(
            LoadData.datetime >= test_start,
            LoadData.datetime <= test_end
        ).order_by(LoadData.datetime).all()

        actual_df = pd.DataFrame([{
            'datetime': r.datetime,
            'actual_mw': r.load_mw
        } for r in load_records])

    print(f"Weather records: {len(weather_df)}")
    print(f"Actual load records: {len(actual_df)}")

    # Generate predictions
    pred_df = predict(model, preprocessor_data, config, feature_columns, weather_df)

    # Merge with actual
    result_df = pd.merge(pred_df, actual_df, on='datetime', how='inner')

    # Calculate metrics
    mape = np.mean(np.abs((result_df['actual_mw'] - result_df['predicted_mw']) / result_df['actual_mw'])) * 100
    mae = np.mean(np.abs(result_df['actual_mw'] - result_df['predicted_mw']))

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Predictions: {len(result_df)}")
    print(f"MAPE: {mape:.2f}%")
    print(f"MAE: {mae:.1f} MW")
    print(f"\nSample predictions:")
    print(result_df[['datetime', 'predicted_mw', 'actual_mw']].head(10).to_string(index=False))

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), "test_results.csv")
    result_df.to_csv(output_path, index=False)
    print(f"\nFull results saved to: {output_path}")

    return result_df


def test_with_csv(csv_path: str):
    """Test model with Visual Crossing weather CSV file."""
    print("\n" + "="*60)
    print(f"TESTING WITH CSV FILE")
    print(f"File: {csv_path}")
    print("="*60)

    # Parse Visual Crossing format
    weather_df = parse_visual_crossing_csv(csv_path)

    print(f"\nLoaded {len(weather_df)} weather records")
    print(f"Date range: {weather_df['datetime'].min()} to {weather_df['datetime'].max()}")
    print(f"Columns: {list(weather_df.columns)}")

    # Load model
    model, preprocessor_data, config, feature_columns = load_model_and_preprocessor()

    # Generate predictions
    pred_df = predict(model, preprocessor_data, config, feature_columns, weather_df)

    print(f"\n{'='*60}")
    print("PREDICTIONS")
    print(f"{'='*60}")
    print(f"Generated {len(pred_df)} predictions")

    # Statistics
    print(f"\nStatistics:")
    print(f"  Min: {pred_df['predicted_mw'].min():.1f} MW")
    print(f"  Max: {pred_df['predicted_mw'].max():.1f} MW")
    print(f"  Mean: {pred_df['predicted_mw'].mean():.1f} MW")

    print(f"\nSample predictions (first 24 hours):")
    print(pred_df.head(24).to_string(index=False))

    # Save results
    output_path = csv_path.replace('.csv', '_predictions.csv')
    pred_df.to_csv(output_path, index=False)
    print(f"\n" + "="*60)
    print(f"PREDICTIONS SAVED TO: {output_path}")
    print("="*60)

    return pred_df


def main():
    print("""
================================================================
         LOAD FORECASTING MODEL - TEST SCRIPT

  Model: Weather-Only LSTM with Attention
  Expected MAPE: ~2.85%
================================================================
    """)

    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        if not os.path.exists(csv_path):
            print(f"Error: File not found: {csv_path}")
            sys.exit(1)
        test_with_csv(csv_path)
    else:
        print("Usage:")
        print("  python test_model.py                    # Test with database")
        print("  python test_model.py weather.csv        # Test with CSV file")
        print("\nRunning database test...\n")
        test_with_database()


if __name__ == "__main__":
    main()
