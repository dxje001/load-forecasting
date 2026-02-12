"""
Train Both Model Types for Load Forecasting

Model 1: Weather-only model (no lag features) - for pure weather-based forecasting
Model 2: Full model with lag features - higher accuracy but requires historical load data

Usage:
    py train_both_models.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Optional, Tuple
import pickle
import time

from database import init_database, session_scope
from database.models import LoadData, WeatherData, Holiday
from sklearn.preprocessing import StandardScaler
from utils import setup_logging, get_logger

setup_logging()
logger = get_logger("train_both")


# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================

class LSTMModel(nn.Module):
    """LSTM model with attention for load forecasting."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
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

        # Attention
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )

        # Output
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


# =============================================================================
# PREPROCESSOR
# =============================================================================

class FlexiblePreprocessor:
    """Preprocessor that can work with or without lag features."""

    def __init__(self, use_lag_features: bool = False):
        self.use_lag_features = use_lag_features
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.feature_columns = []

    def prepare_dataset(
        self,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """Load and merge load + weather data."""

        with session_scope() as session:
            # Load data
            load_records = session.query(LoadData).filter(
                LoadData.datetime >= start_date,
                LoadData.datetime <= end_date
            ).order_by(LoadData.datetime).all()

            weather_records = session.query(WeatherData).filter(
                WeatherData.datetime >= start_date,
                WeatherData.datetime <= end_date
            ).order_by(WeatherData.datetime).all()

            holiday_records = session.query(Holiday).all()

            # Convert to DataFrames inside session scope
            load_df = pd.DataFrame([{
                'datetime': r.datetime,
                'load_mw': r.load_mw
            } for r in load_records])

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

            holidays = set()
            for r in holiday_records:
                if r.date:
                    holidays.add(r.date.date() if hasattr(r.date, 'date') else r.date)

        if load_df.empty or weather_df.empty:
            raise ValueError("No data found in database")

        # Merge
        df = pd.merge(load_df, weather_df, on='datetime', how='inner')
        df = df.sort_values('datetime').reset_index(drop=True)

        # Fill missing weather values
        weather_cols = ['temp', 'feelslike', 'humidity', 'dew', 'windspeed', 'cloudcover', 'pressure']
        for col in weather_cols:
            if col in df.columns:
                df[col] = df[col].ffill().bfill()

        # Add calendar features
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month'] = df['datetime'].dt.month
        df['day_of_year'] = df['datetime'].dt.dayofyear
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_holiday'] = df['datetime'].dt.date.apply(lambda x: 1 if x in holidays else 0)

        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Time of day features
        df['is_morning'] = ((df['hour'] >= 6) & (df['hour'] < 10)).astype(int)
        df['is_daytime'] = ((df['hour'] >= 10) & (df['hour'] < 18)).astype(int)
        df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)

        # Temperature features
        df['heating_degree'] = np.maximum(0, 18 - df['feelslike'])
        df['cooling_degree'] = np.maximum(0, df['feelslike'] - 24)

        if self.use_lag_features:
            # Load lag features
            for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
                df[f'load_lag_{lag}h'] = df['load_mw'].shift(lag)

            # Rolling statistics
            for window in [6, 12, 24]:
                df[f'load_roll_mean_{window}h'] = df['load_mw'].rolling(window, min_periods=1).mean()
                df[f'load_roll_std_{window}h'] = df['load_mw'].rolling(window, min_periods=1).std().fillna(0)

        # Drop rows with NaN
        df = df.dropna().reset_index(drop=True)

        return df

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns based on mode."""

        # Base weather features
        features = ['temp', 'feelslike', 'humidity', 'dew', 'windspeed', 'cloudcover', 'pressure']

        # Calendar features
        features += ['hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday']

        # Cyclical features
        features += ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos']

        # Time of day
        features += ['is_morning', 'is_daytime', 'is_evening']

        # Temperature features
        features += ['heating_degree', 'cooling_degree']

        if self.use_lag_features:
            # Lag features
            for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
                features.append(f'load_lag_{lag}h')

            # Rolling features
            for window in [6, 12, 24]:
                features.append(f'load_roll_mean_{window}h')
                features.append(f'load_roll_std_{window}h')

        # Filter to only existing columns
        features = [f for f in features if f in df.columns]

        return features

    def prepare_for_training(
        self,
        train_start: datetime,
        train_end: datetime,
        val_start: datetime,
        val_end: datetime,
        sequence_length: int = 24
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """Prepare data for training."""

        # Load full date range with buffer
        buffer_days = 8 if self.use_lag_features else 2
        full_start = train_start - timedelta(days=buffer_days)

        df = self.prepare_dataset(full_start, val_end)

        # Get feature columns
        self.feature_columns = self.get_feature_columns(df)
        print(f"Using {len(self.feature_columns)} features")

        # Split into train/val
        train_mask = (df['datetime'] >= train_start) & (df['datetime'] <= train_end)
        val_mask = (df['datetime'] >= val_start) & (df['datetime'] <= val_end)

        train_df = df[train_mask].reset_index(drop=True)
        val_df = df[val_mask].reset_index(drop=True)

        # Fit scalers on training data
        X_train_raw = train_df[self.feature_columns].values.astype(np.float32)
        y_train_raw = train_df['load_mw'].values.astype(np.float32)

        self.feature_scaler.fit(X_train_raw)
        self.target_scaler.fit(y_train_raw.reshape(-1, 1))

        # Transform all data
        X_train_scaled = self.feature_scaler.transform(X_train_raw)
        y_train_scaled = self.target_scaler.transform(y_train_raw.reshape(-1, 1)).flatten()

        X_val_raw = val_df[self.feature_columns].values.astype(np.float32)
        y_val_raw = val_df['load_mw'].values.astype(np.float32)

        X_val_scaled = self.feature_scaler.transform(X_val_raw)
        y_val_scaled = self.target_scaler.transform(y_val_raw.reshape(-1, 1)).flatten()

        # Create sequences
        def create_sequences(X, y, seq_len):
            X_seq, y_seq = [], []
            for i in range(seq_len, len(X)):
                X_seq.append(X[i - seq_len:i])
                y_seq.append(y[i])
            return np.array(X_seq), np.array(y_seq)

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, sequence_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, sequence_length)

        return X_train_seq, y_train_seq, X_val_seq, y_val_seq, df

    def inverse_transform_target(self, y_scaled):
        """Convert scaled predictions back to original scale."""
        if len(y_scaled.shape) == 1:
            y_scaled = y_scaled.reshape(-1, 1)
        return self.target_scaler.inverse_transform(y_scaled).flatten()

    def save(self, path: str):
        """Save preprocessor state."""
        data = {
            'feature_scaler': self.feature_scaler,
            'target_scaler': self.target_scaler,
            'feature_columns': self.feature_columns,
            'use_lag_features': self.use_lag_features
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path: str):
        """Load preprocessor state."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.feature_scaler = data['feature_scaler']
        self.target_scaler = data['target_scaler']
        self.feature_columns = data['feature_columns']
        self.use_lag_features = data.get('use_lag_features', False)


# =============================================================================
# TRAINING
# =============================================================================

def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean(np.abs(y_true - y_pred))


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    preprocessor: FlexiblePreprocessor,
    config: dict,
    model_name: str
) -> Tuple[nn.Module, float, dict]:
    """Train a single model."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining {model_name}")
    print(f"Device: {device}")

    # Create dataloaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_val)
    )

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)

    # Create model
    model = LSTMModel(
        input_size=X_train.shape[2],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        bidirectional=config['bidirectional']
    ).to(device)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training setup
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    # Training loop
    best_val_mape = float('inf')
    best_model_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_mape': [], 'val_mae': []}

    print(f"\n{'Epoch':>5} | {'Train Loss':>11} | {'Val Loss':>11} | {'Val MAPE':>9} | {'Val MAE':>9}")
    print("-" * 60)

    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(X_batch)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                val_loss += loss.item() * len(X_batch)

                all_preds.extend(predictions.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())

        val_loss /= len(val_loader.dataset)

        # Calculate metrics
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        preds_original = preprocessor.inverse_transform_target(all_preds)
        targets_original = preprocessor.inverse_transform_target(all_targets)

        val_mape = calculate_mape(targets_original, preds_original)
        val_mae = calculate_mae(targets_original, preds_original)

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mape'].append(val_mape)
        history['val_mae'].append(val_mae)

        # Check for improvement
        if val_mape < best_val_mape:
            best_val_mape = val_mape
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            marker = " *"
        else:
            patience_counter += 1
            marker = ""

        if (epoch + 1) % 5 == 0 or epoch == 0 or marker:
            print(f"{epoch+1:>5} | {train_loss:>11.6f} | {val_loss:>11.6f} | {val_mape:>8.2f}% | {val_mae:>8.1f}{marker}")

        if patience_counter >= config['patience']:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_model_state)
    return model, best_val_mape, history


def main():
    print("=" * 70)
    print("TRAINING BOTH MODEL TYPES FOR LOAD FORECASTING")
    print("=" * 70)

    init_database()

    # Configuration
    config = {
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.2,
        'bidirectional': True,
        'learning_rate': 0.002,
        'weight_decay': 1e-5,
        'batch_size': 128,
        'epochs': 100,
        'patience': 15,
        'sequence_length': 24
    }

    print("\nConfiguration:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    # Date ranges
    train_start = datetime(2018, 1, 1)
    train_end = datetime(2021, 7, 31, 23, 59, 59)
    val_start = datetime(2021, 8, 1)
    val_end = datetime(2021, 8, 31, 23, 59, 59)

    print(f"\nDate ranges:")
    print(f"  Train: {train_start.date()} to {train_end.date()}")
    print(f"  Val:   {val_start.date()} to {val_end.date()}")

    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results = {}

    # =========================================================================
    # MODEL 1: Weather-only (no lag features)
    # =========================================================================
    print("\n" + "=" * 70)
    print("MODEL 1: WEATHER-ONLY (No Lag Features)")
    print("=" * 70)

    preprocessor_weather = FlexiblePreprocessor(use_lag_features=False)

    print("\nPreparing data...")
    X_train_w, y_train_w, X_val_w, y_val_w, _ = preprocessor_weather.prepare_for_training(
        train_start, train_end, val_start, val_end, config['sequence_length']
    )

    print(f"Train shape: {X_train_w.shape}, Val shape: {X_val_w.shape}")

    start_time = time.time()
    model_weather, mape_weather, history_weather = train_model(
        X_train_w, y_train_w, X_val_w, y_val_w,
        preprocessor_weather, config, "Weather-Only Model"
    )
    time_weather = time.time() - start_time

    # Save weather-only model
    model_path_weather = os.path.join(models_dir, f"model_weather_{timestamp}.pt")
    preprocessor_path_weather = os.path.join(models_dir, f"preprocessor_weather_{timestamp}.pkl")

    torch.save({
        'model_state_dict': model_weather.state_dict(),
        'config': config,
        'input_size': X_train_w.shape[2],
        'feature_columns': preprocessor_weather.feature_columns,
        'use_lag_features': False,
        'model_type': 'weather_only'
    }, model_path_weather)

    preprocessor_weather.save(preprocessor_path_weather)

    results['weather_only'] = {
        'mape': mape_weather,
        'time': time_weather,
        'model_path': model_path_weather,
        'preprocessor_path': preprocessor_path_weather,
        'features': len(preprocessor_weather.feature_columns)
    }

    print(f"\nWeather-Only Model saved: {os.path.basename(model_path_weather)}")
    print(f"Best MAPE: {mape_weather:.2f}%")

    # =========================================================================
    # MODEL 2: Full model with lag features
    # =========================================================================
    print("\n" + "=" * 70)
    print("MODEL 2: FULL MODEL (With Lag Features)")
    print("=" * 70)

    preprocessor_full = FlexiblePreprocessor(use_lag_features=True)

    print("\nPreparing data...")
    X_train_f, y_train_f, X_val_f, y_val_f, _ = preprocessor_full.prepare_for_training(
        train_start, train_end, val_start, val_end, config['sequence_length']
    )

    print(f"Train shape: {X_train_f.shape}, Val shape: {X_val_f.shape}")

    start_time = time.time()
    model_full, mape_full, history_full = train_model(
        X_train_f, y_train_f, X_val_f, y_val_f,
        preprocessor_full, config, "Full Model (with Lag)"
    )
    time_full = time.time() - start_time

    # Save full model
    model_path_full = os.path.join(models_dir, f"model_full_{timestamp}.pt")
    preprocessor_path_full = os.path.join(models_dir, f"preprocessor_full_{timestamp}.pkl")

    torch.save({
        'model_state_dict': model_full.state_dict(),
        'config': config,
        'input_size': X_train_f.shape[2],
        'feature_columns': preprocessor_full.feature_columns,
        'use_lag_features': True,
        'model_type': 'full_with_lag'
    }, model_path_full)

    preprocessor_full.save(preprocessor_path_full)

    results['full_with_lag'] = {
        'mape': mape_full,
        'time': time_full,
        'model_path': model_path_full,
        'preprocessor_path': preprocessor_path_full,
        'features': len(preprocessor_full.feature_columns)
    }

    print(f"\nFull Model saved: {os.path.basename(model_path_full)}")
    print(f"Best MAPE: {mape_full:.2f}%")

    # =========================================================================
    # COMPARISON
    # =========================================================================
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    print(f"\n{'Model':<25} | {'Features':>8} | {'MAPE':>8} | {'Time':>8}")
    print("-" * 60)
    print(f"{'Weather-Only':<25} | {results['weather_only']['features']:>8} | {results['weather_only']['mape']:>7.2f}% | {results['weather_only']['time']:>7.1f}s")
    print(f"{'Full (with Lag)':<25} | {results['full_with_lag']['features']:>8} | {results['full_with_lag']['mape']:>7.2f}% | {results['full_with_lag']['time']:>7.1f}s")

    print(f"\nMAPE improvement with lag features: {results['weather_only']['mape'] - results['full_with_lag']['mape']:.2f}%")

    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)
    print("""
Weather-Only Model:
  - Use for: Forecasting when only weather data is available
  - Best for: Long-term forecasts, new deployment without historical load data
  - Limitation: Lower accuracy without historical patterns

Full Model (with Lag):
  - Use for: Short-term forecasting with available historical load data
  - Best for: Day-ahead forecasts, operational planning
  - Limitation: Requires recent load data for inference
""")

    print(f"\nModel files saved in: {models_dir}")


if __name__ == "__main__":
    main()
