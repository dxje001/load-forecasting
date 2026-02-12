"""
Multiple Training Iterations with Different Hyperparameters

Runs 3 iterations to find optimal model configuration.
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
from typing import List, Tuple
import pickle
import time
import json

from database import init_database, session_scope
from database.models import LoadData, WeatherData, Holiday
from sklearn.preprocessing import StandardScaler
from utils import setup_logging, get_logger

setup_logging()
logger = get_logger("train_iterations")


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


class FlexiblePreprocessor:
    """Preprocessor that can work with or without lag features."""

    def __init__(self, use_lag_features: bool = False):
        self.use_lag_features = use_lag_features
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.feature_columns = []

    def prepare_dataset(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        with session_scope() as session:
            load_records = session.query(LoadData).filter(
                LoadData.datetime >= start_date,
                LoadData.datetime <= end_date
            ).order_by(LoadData.datetime).all()

            weather_records = session.query(WeatherData).filter(
                WeatherData.datetime >= start_date,
                WeatherData.datetime <= end_date
            ).order_by(WeatherData.datetime).all()

            holiday_records = session.query(Holiday).all()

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

        df = pd.merge(load_df, weather_df, on='datetime', how='inner')
        df = df.sort_values('datetime').reset_index(drop=True)

        weather_cols = ['temp', 'feelslike', 'humidity', 'dew', 'windspeed', 'cloudcover', 'pressure']
        for col in weather_cols:
            if col in df.columns:
                df[col] = df[col].ffill().bfill()

        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month'] = df['datetime'].dt.month
        df['day_of_year'] = df['datetime'].dt.dayofyear
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_holiday'] = df['datetime'].dt.date.apply(lambda x: 1 if x in holidays else 0)

        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        df['is_morning'] = ((df['hour'] >= 6) & (df['hour'] < 10)).astype(int)
        df['is_daytime'] = ((df['hour'] >= 10) & (df['hour'] < 18)).astype(int)
        df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)

        df['heating_degree'] = np.maximum(0, 18 - df['feelslike'])
        df['cooling_degree'] = np.maximum(0, df['feelslike'] - 24)

        if self.use_lag_features:
            for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
                df[f'load_lag_{lag}h'] = df['load_mw'].shift(lag)

            for window in [6, 12, 24]:
                df[f'load_roll_mean_{window}h'] = df['load_mw'].rolling(window, min_periods=1).mean()
                df[f'load_roll_std_{window}h'] = df['load_mw'].rolling(window, min_periods=1).std().fillna(0)

        df = df.dropna().reset_index(drop=True)
        return df

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        features = ['temp', 'feelslike', 'humidity', 'dew', 'windspeed', 'cloudcover', 'pressure']
        features += ['hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday']
        features += ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos']
        features += ['is_morning', 'is_daytime', 'is_evening']
        features += ['heating_degree', 'cooling_degree']

        if self.use_lag_features:
            for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
                features.append(f'load_lag_{lag}h')
            for window in [6, 12, 24]:
                features.append(f'load_roll_mean_{window}h')
                features.append(f'load_roll_std_{window}h')

        return [f for f in features if f in df.columns]

    def prepare_for_training(
        self,
        train_start: datetime,
        train_end: datetime,
        val_start: datetime,
        val_end: datetime,
        sequence_length: int = 24
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        buffer_days = 8 if self.use_lag_features else 2
        full_start = train_start - timedelta(days=buffer_days)

        df = self.prepare_dataset(full_start, val_end)
        self.feature_columns = self.get_feature_columns(df)

        train_mask = (df['datetime'] >= train_start) & (df['datetime'] <= train_end)
        val_mask = (df['datetime'] >= val_start) & (df['datetime'] <= val_end)

        train_df = df[train_mask].reset_index(drop=True)
        val_df = df[val_mask].reset_index(drop=True)

        X_train_raw = train_df[self.feature_columns].values.astype(np.float32)
        y_train_raw = train_df['load_mw'].values.astype(np.float32)

        self.feature_scaler.fit(X_train_raw)
        self.target_scaler.fit(y_train_raw.reshape(-1, 1))

        X_train_scaled = self.feature_scaler.transform(X_train_raw)
        y_train_scaled = self.target_scaler.transform(y_train_raw.reshape(-1, 1)).flatten()

        X_val_raw = val_df[self.feature_columns].values.astype(np.float32)
        y_val_raw = val_df['load_mw'].values.astype(np.float32)

        X_val_scaled = self.feature_scaler.transform(X_val_raw)
        y_val_scaled = self.target_scaler.transform(y_val_raw.reshape(-1, 1)).flatten()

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
        if len(y_scaled.shape) == 1:
            y_scaled = y_scaled.reshape(-1, 1)
        return self.target_scaler.inverse_transform(y_scaled).flatten()

    def save(self, path: str):
        data = {
            'feature_scaler': self.feature_scaler,
            'target_scaler': self.target_scaler,
            'feature_columns': self.feature_columns,
            'use_lag_features': self.use_lag_features
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)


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
) -> Tuple[nn.Module, float, float, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining {model_name}")
    print(f"Config: hidden={config['hidden_size']}, layers={config['num_layers']}, seq={config['sequence_length']}, lr={config['learning_rate']}")

    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)

    model = LSTMModel(
        input_size=X_train.shape[2],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        bidirectional=config['bidirectional']
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    best_val_mape = float('inf')
    best_val_mae = float('inf')
    best_model_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_mape': [], 'val_mae': []}

    for epoch in range(config['epochs']):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(X_batch)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                val_loss += loss.item() * len(X_batch)
                all_preds.extend(predictions.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())
        val_loss /= len(val_loader.dataset)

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

        if val_mape < best_val_mape:
            best_val_mape = val_mape
            best_val_mae = val_mae
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: MAPE={val_mape:.2f}%, MAE={val_mae:.1f}")

        if patience_counter >= config['patience']:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_model_state)
    return model, best_val_mape, best_val_mae, history


def run_iteration(iteration: int, configs: list, train_start, train_end, val_start, val_end, models_dir):
    """Run one iteration with given configs for weather-only and full models."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = []

    for model_type in ['weather', 'full']:
        use_lag = model_type == 'full'
        config = configs[0] if model_type == 'weather' else configs[1]

        print(f"\n{'='*60}")
        print(f"ITERATION {iteration} - {model_type.upper()} MODEL")
        print(f"{'='*60}")

        preprocessor = FlexiblePreprocessor(use_lag_features=use_lag)

        print("Preparing data...")
        X_train, y_train, X_val, y_val, _ = preprocessor.prepare_for_training(
            train_start, train_end, val_start, val_end, config['sequence_length']
        )
        print(f"Features: {len(preprocessor.feature_columns)}, Train: {X_train.shape}, Val: {X_val.shape}")

        start_time = time.time()
        model, best_mape, best_mae, history = train_model(
            X_train, y_train, X_val, y_val,
            preprocessor, config, f"{model_type.capitalize()} Model (Iter {iteration})"
        )
        train_time = time.time() - start_time

        # Save model
        model_path = os.path.join(models_dir, f"model_{model_type}_iter{iteration}_{timestamp}.pt")
        preprocessor_path = os.path.join(models_dir, f"preprocessor_{model_type}_iter{iteration}_{timestamp}.pkl")

        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config,
            'input_size': X_train.shape[2],
            'feature_columns': preprocessor.feature_columns,
            'use_lag_features': use_lag,
            'model_type': f'{model_type}_only' if model_type == 'weather' else 'full_with_lag',
            'iteration': iteration
        }, model_path)

        preprocessor.save(preprocessor_path)

        result = {
            'iteration': iteration,
            'model_type': model_type,
            'config': config,
            'mape': best_mape,
            'mae': best_mae,
            'features': len(preprocessor.feature_columns),
            'train_time': train_time,
            'model_path': model_path
        }
        results.append(result)

        print(f"\nResult: MAPE={best_mape:.2f}%, MAE={best_mae:.1f} MW")
        print(f"Saved: {os.path.basename(model_path)}")

    return results


def main():
    print("="*70)
    print("TRAINING ITERATIONS - HYPERPARAMETER SEARCH")
    print("="*70)

    init_database()

    # Date ranges
    train_start = datetime(2018, 1, 1)
    train_end = datetime(2021, 7, 31, 23, 59, 59)
    val_start = datetime(2021, 8, 1)
    val_end = datetime(2021, 8, 31, 23, 59, 59)

    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)

    # Define 3 different configurations for each iteration
    iterations_configs = [
        # Iteration 1: Larger hidden size
        [
            {  # Weather-only
                'hidden_size': 128,
                'num_layers': 2,
                'dropout': 0.2,
                'bidirectional': True,
                'learning_rate': 0.001,
                'weight_decay': 1e-5,
                'batch_size': 64,
                'epochs': 150,
                'patience': 20,
                'sequence_length': 24
            },
            {  # Full with lag
                'hidden_size': 128,
                'num_layers': 2,
                'dropout': 0.2,
                'bidirectional': True,
                'learning_rate': 0.001,
                'weight_decay': 1e-5,
                'batch_size': 64,
                'epochs': 150,
                'patience': 20,
                'sequence_length': 24
            }
        ],
        # Iteration 2: Longer sequence
        [
            {  # Weather-only
                'hidden_size': 64,
                'num_layers': 3,
                'dropout': 0.3,
                'bidirectional': True,
                'learning_rate': 0.002,
                'weight_decay': 1e-4,
                'batch_size': 128,
                'epochs': 150,
                'patience': 20,
                'sequence_length': 48
            },
            {  # Full with lag
                'hidden_size': 64,
                'num_layers': 3,
                'dropout': 0.3,
                'bidirectional': True,
                'learning_rate': 0.002,
                'weight_decay': 1e-4,
                'batch_size': 128,
                'epochs': 150,
                'patience': 20,
                'sequence_length': 48
            }
        ],
        # Iteration 3: Balanced config with more layers
        [
            {  # Weather-only
                'hidden_size': 96,
                'num_layers': 3,
                'dropout': 0.25,
                'bidirectional': True,
                'learning_rate': 0.0015,
                'weight_decay': 5e-5,
                'batch_size': 96,
                'epochs': 150,
                'patience': 25,
                'sequence_length': 36
            },
            {  # Full with lag
                'hidden_size': 96,
                'num_layers': 3,
                'dropout': 0.25,
                'bidirectional': True,
                'learning_rate': 0.0015,
                'weight_decay': 5e-5,
                'batch_size': 96,
                'epochs': 150,
                'patience': 25,
                'sequence_length': 36
            }
        ]
    ]

    all_results = []

    for i, configs in enumerate(iterations_configs, 1):
        print(f"\n{'#'*70}")
        print(f"# ITERATION {i} OF 3")
        print(f"{'#'*70}")

        results = run_iteration(i, configs, train_start, train_end, val_start, val_end, models_dir)
        all_results.extend(results)

    # Summary
    print("\n" + "="*70)
    print("FINAL SUMMARY - ALL ITERATIONS")
    print("="*70)

    print(f"\n{'Iter':<5} | {'Type':<10} | {'Hidden':<7} | {'Seq':<5} | {'MAPE':>8} | {'MAE':>8}")
    print("-"*60)

    best_weather = None
    best_full = None

    for r in all_results:
        print(f"{r['iteration']:<5} | {r['model_type']:<10} | {r['config']['hidden_size']:<7} | "
              f"{r['config']['sequence_length']:<5} | {r['mape']:>7.2f}% | {r['mae']:>7.1f}")

        if r['model_type'] == 'weather':
            if best_weather is None or r['mape'] < best_weather['mape']:
                best_weather = r
        else:
            if best_full is None or r['mape'] < best_full['mape']:
                best_full = r

    print("\n" + "="*70)
    print("BEST MODELS")
    print("="*70)

    if best_weather:
        print(f"\nBest Weather-Only: MAPE={best_weather['mape']:.2f}%, MAE={best_weather['mae']:.1f}")
        print(f"  Config: hidden={best_weather['config']['hidden_size']}, seq={best_weather['config']['sequence_length']}")
        print(f"  File: {os.path.basename(best_weather['model_path'])}")

    if best_full:
        print(f"\nBest Full Model: MAPE={best_full['mape']:.2f}%, MAE={best_full['mae']:.1f}")
        print(f"  Config: hidden={best_full['config']['hidden_size']}, seq={best_full['config']['sequence_length']}")
        print(f"  File: {os.path.basename(best_full['model_path'])}")

    # Save results summary
    summary_path = os.path.join(models_dir, f"training_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_path, 'w') as f:
        json.dump({
            'all_results': [{k: v for k, v in r.items() if k != 'config' or True} for r in all_results],
            'best_weather': best_weather,
            'best_full': best_full
        }, f, indent=2, default=str)

    print(f"\nSummary saved to: {os.path.basename(summary_path)}")


if __name__ == "__main__":
    main()
