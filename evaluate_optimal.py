"""Evaluate optimal model on September 2021 test period."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datetime import datetime, timedelta

from database import init_database, session_scope, LoadData
from services.advanced_preprocessing import AdvancedPreprocessor
from utils import setup_logging, get_logger

setup_logging()
logger = get_logger("evaluation")


class ImprovedLSTM(nn.Module):
    """Same architecture as in train_optimal_model.py"""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        lstm_output_size = hidden_size * self.num_directions
        self.layer_norm = nn.LayerNorm(lstm_output_size)

        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )

        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = self.layer_norm(lstm_out)
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        out = self.fc(context)
        return out.squeeze(-1)


def calculate_mape(actual, predicted):
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def calculate_mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))


def calculate_rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


def main():
    print("=" * 60)
    print("OPTIMAL MODEL EVALUATION ON SEPTEMBER 2020")
    print("=" * 60)

    init_database()

    # Load model
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    model_path = os.path.join(models_dir, "optimal_model_20260122_153540.pt")
    preprocessor_path = os.path.join(models_dir, "optimal_preprocessor_20260122_153540.pkl")

    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return

    print(f"\nLoading model: {os.path.basename(model_path)}")

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    input_size = checkpoint['input_size']

    print(f"Config: {config}")

    # Create model
    model = ImprovedLSTM(
        input_size=input_size,
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=0,  # No dropout during inference
        bidirectional=config['bidirectional']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load preprocessor
    preprocessor = AdvancedPreprocessor()
    preprocessor.load(preprocessor_path)

    print(f"Features: {len(preprocessor.feature_columns)}")

    # Prepare test data for September 2020
    test_start = datetime(2020, 9, 1)
    test_end = datetime(2020, 9, 7, 23, 59, 59)  # First week

    print(f"\nTest period: {test_start.date()} to {test_end.date()}")

    # Need data from before test_start for sequence and lag features
    buffer_days = 14  # For lag features + sequence
    buffer_start = test_start - timedelta(days=buffer_days)

    # Prepare dataset
    print("\nPreparing test data...")
    df = preprocessor.prepare_dataset(
        start_date=buffer_start,
        end_date=test_end,
        include_lag_features=True,
        exclude_holidays=False  # Don't exclude holidays for test
    )

    # Filter to test period only for predictions
    test_mask = (df['datetime'] >= test_start) & (df['datetime'] <= test_end)
    test_df = df[test_mask].reset_index(drop=True)

    print(f"Test samples: {len(test_df)}")

    if len(test_df) == 0:
        print("No test data available!")
        return

    # Get features
    feature_cols = preprocessor.feature_columns
    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df['load_mw'].values.astype(np.float32)
    test_datetimes = test_df['datetime'].values

    # Scale features
    X_test_scaled = preprocessor.feature_scaler.transform(X_test)
    y_test_scaled = preprocessor.target_scaler.transform(y_test.reshape(-1, 1)).flatten()

    # Create sequences - use full dataset (with buffer) for sequences
    # Get features for full dataset including buffer
    full_mask = df['datetime'] <= test_end
    full_df = df[full_mask].reset_index(drop=True)

    X_full = full_df[feature_cols].values.astype(np.float32)
    y_full = full_df['load_mw'].values.astype(np.float32)
    full_datetimes = full_df['datetime'].values

    X_full_scaled = preprocessor.feature_scaler.transform(X_full)
    y_full_scaled = preprocessor.target_scaler.transform(y_full.reshape(-1, 1)).flatten()

    # Create sequences for all data, but filter to test period
    seq_len = config['sequence_length']
    X_seq, y_seq, dt_seq = [], [], []
    for i in range(seq_len, len(X_full_scaled)):
        dt = full_datetimes[i]
        # Only include sequences in test period
        if pd.to_datetime(dt) >= pd.to_datetime(test_start) and pd.to_datetime(dt) <= pd.to_datetime(test_end):
            X_seq.append(X_full_scaled[i - seq_len:i])
            y_seq.append(y_full_scaled[i])
            dt_seq.append(dt)

    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)

    print(f"Test sequences: {X_seq.shape}")

    # Predict
    print("\nGenerating predictions...")
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_seq)
        preds_scaled = model(X_tensor).numpy()

    # Inverse transform
    preds = preprocessor.inverse_transform_target(preds_scaled)
    targets = preprocessor.inverse_transform_target(y_seq)

    # Calculate metrics
    mape = calculate_mape(targets, preds)
    mae = calculate_mae(targets, preds)
    rmse = calculate_rmse(targets, preds)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"MAPE:  {mape:.2f}%")
    print(f"MAE:   {mae:.2f} MW")
    print(f"RMSE:  {rmse:.2f} MW")

    # Create results dataframe
    results_df = pd.DataFrame({
        'datetime': dt_seq,
        'actual_load_mw': targets,
        'predicted_load_mw': preds
    })

    # Daily MAPE breakdown
    print("\n" + "-" * 60)
    print("Daily MAPE breakdown:")
    print("-" * 60)

    results_df['date'] = pd.to_datetime(results_df['datetime']).dt.date
    for date, group in results_df.groupby('date'):
        daily_mape = calculate_mape(group['actual_load_mw'].values, group['predicted_load_mw'].values)
        print(f"  {date}: {daily_mape:.2f}%")

    # Sample predictions
    print("\n" + "-" * 60)
    print("Sample Predictions (first 20 hours):")
    print("-" * 60)
    print(f"{'DateTime':>20} | {'Actual':>10} | {'Predicted':>10} | {'Error %':>8}")
    print("-" * 60)

    for i in range(min(20, len(results_df))):
        row = results_df.iloc[i]
        error_pct = abs(row['actual_load_mw'] - row['predicted_load_mw']) / row['actual_load_mw'] * 100
        dt_str = str(row['datetime'])[:19]
        print(f"{dt_str:>20} | {row['actual_load_mw']:>10.1f} | {row['predicted_load_mw']:>10.1f} | {error_pct:>7.2f}%")

    # Export results
    exports_dir = os.path.join(os.path.dirname(__file__), "exports")
    os.makedirs(exports_dir, exist_ok=True)
    results_file = os.path.join(exports_dir, f"optimal_evaluation_sept2021_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    results_df.to_csv(results_file, index=False)
    print(f"\nResults exported to: {results_file}")


if __name__ == "__main__":
    main()
