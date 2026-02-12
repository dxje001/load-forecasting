"""
Optimized Model Training for Best MAPE

Uses advanced features:
- Lag features (load from previous hours/days)
- Rolling statistics
- Cyclical time encoding
- Temperature features

Author: Load Forecasting Team
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
import time

from database import init_database
from services.advanced_preprocessing import AdvancedPreprocessor
from utils import setup_logging, get_logger

setup_logging()
logger = get_logger("optimized_training")


class OptimizedLSTM(nn.Module):
    """Optimized LSTM with attention for load forecasting."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Input batch normalization
        self.input_bn = nn.BatchNorm1d(input_size)

        # LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        lstm_out_size = hidden_size * self.num_directions

        # Layer normalization
        self.layer_norm = nn.LayerNorm(lstm_out_size)

        # Attention
        self.attention = nn.Sequential(
            nn.Linear(lstm_out_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )

        # Output head
        self.fc = nn.Sequential(
            nn.Linear(lstm_out_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_size // 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)

    def forward(self, x):
        batch_size, seq_len, features = x.shape

        # Input normalization
        x = x.transpose(1, 2)  # (batch, features, seq_len)
        x = self.input_bn(x)
        x = x.transpose(1, 2)  # (batch, seq_len, features)

        # LSTM
        lstm_out, _ = self.lstm(x)

        # Layer norm
        lstm_out = self.layer_norm(lstm_out)

        # Attention
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)

        # Output
        out = self.fc(context)
        return out.squeeze(-1)


def calculate_mape(y_true, y_pred):
    """Calculate MAPE."""
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_mae(y_true, y_pred):
    """Calculate MAE."""
    return np.mean(np.abs(y_true - y_pred))


def train_model(X_train, y_train, X_val, y_val, preprocessor, config):
    """Train model and return best model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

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
    model = OptimizedLSTM(
        input_size=X_train.shape[2],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        bidirectional=config['bidirectional']
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params:,}", flush=True)

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # Cosine annealing scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-6
    )

    # Training
    best_val_mape = float('inf')
    best_model_state = None
    patience_counter = 0
    history = []

    print(f"\n{'Epoch':>5} | {'Train Loss':>11} | {'Val Loss':>11} | {'Val MAPE':>9} | {'Val MAE':>9} | {'LR':>10}", flush=True)
    print("-" * 70, flush=True)

    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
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
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                val_loss += criterion(pred, y_batch).item() * len(X_batch)
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())

        val_loss /= len(val_loader.dataset)

        # Calculate metrics on original scale
        preds_orig = preprocessor.inverse_transform_target(np.array(all_preds))
        targets_orig = preprocessor.inverse_transform_target(np.array(all_targets))
        val_mape = calculate_mape(targets_orig, preds_orig)
        val_mae = calculate_mae(targets_orig, preds_orig)

        # Scheduler step
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Track history
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_mape': val_mape,
            'val_mae': val_mae
        })

        # Check improvement
        marker = ""
        if val_mape < best_val_mape:
            best_val_mape = val_mape
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            marker = " *"
        else:
            patience_counter += 1

        # Print every 5 epochs or on improvement
        if (epoch + 1) % 5 == 0 or epoch == 0 or marker:
            print(f"{epoch+1:>5} | {train_loss:>11.6f} | {val_loss:>11.6f} | {val_mape:>8.2f}% | {val_mae:>8.1f} | {current_lr:>10.2e}{marker}", flush=True)

        # Early stopping
        if patience_counter >= config['patience']:
            print(f"\nEarly stopping at epoch {epoch + 1}", flush=True)
            break

    # Restore best model
    model.load_state_dict(best_model_state)
    return model, best_val_mape, history


def main():
    print("=" * 60, flush=True)
    print("OPTIMIZED MODEL TRAINING", flush=True)
    print("=" * 60, flush=True)

    init_database()

    # Optimized configuration
    config = {
        'hidden_size': 96,
        'num_layers': 2,
        'dropout': 0.25,
        'bidirectional': True,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'batch_size': 64,
        'epochs': 100,
        'patience': 20,
        'sequence_length': 24
    }

    print("\nConfiguration:", flush=True)
    for k, v in config.items():
        print(f"  {k}: {v}", flush=True)

    # Date ranges
    train_start = datetime(2018, 1, 1)
    train_end = datetime(2021, 7, 31, 23, 59, 59)
    val_start = datetime(2021, 8, 1)
    val_end = datetime(2021, 8, 31, 23, 59, 59)

    print(f"\nTrain: {train_start.date()} to {train_end.date()}", flush=True)
    print(f"Val:   {val_start.date()} to {val_end.date()}", flush=True)

    # Prepare data
    print("\nPreparing data with advanced features...", flush=True)
    preprocessor = AdvancedPreprocessor()

    X_train, y_train, X_val, y_val, df = preprocessor.prepare_for_training(
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        sequence_length=config['sequence_length']
    )

    print(f"\nData shapes:", flush=True)
    print(f"  X_train: {X_train.shape}", flush=True)
    print(f"  X_val:   {X_val.shape}", flush=True)
    print(f"  Features: {len(preprocessor.feature_columns)}", flush=True)

    # Train
    print("\n" + "=" * 60, flush=True)
    print("TRAINING", flush=True)
    print("=" * 60, flush=True)

    start_time = time.time()
    model, best_mape, history = train_model(
        X_train, y_train, X_val, y_val, preprocessor, config
    )
    training_time = time.time() - start_time

    print(f"\n{'=' * 60}", flush=True)
    print("TRAINING COMPLETE", flush=True)
    print(f"{'=' * 60}", flush=True)
    print(f"Best Validation MAPE: {best_mape:.2f}%", flush=True)
    print(f"Training time: {training_time:.1f}s", flush=True)

    # Save model
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(models_dir, f"optimized_model_{timestamp}.pt")
    preprocessor_path = os.path.join(models_dir, f"optimized_preprocessor_{timestamp}.pkl")

    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'best_mape': best_mape,
        'feature_columns': preprocessor.feature_columns,
        'input_size': X_train.shape[2]
    }, model_path)

    preprocessor.save(preprocessor_path)

    print(f"\nModel: {model_path}", flush=True)
    print(f"Preprocessor: {preprocessor_path}", flush=True)

    # Final evaluation
    print(f"\n{'=' * 60}", flush=True)
    print("FINAL EVALUATION ON VALIDATION SET", flush=True)
    print(f"{'=' * 60}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val).to(device)
        preds_scaled = model(X_val_tensor).cpu().numpy()

    preds = preprocessor.inverse_transform_target(preds_scaled)
    targets = preprocessor.inverse_transform_target(y_val)

    final_mape = calculate_mape(targets, preds)
    final_mae = calculate_mae(targets, preds)

    print(f"MAPE: {final_mape:.2f}%", flush=True)
    print(f"MAE:  {final_mae:.1f} MW", flush=True)

    # Sample predictions
    print("\nSample predictions:", flush=True)
    print(f"{'Actual':>10} | {'Predicted':>10} | {'Error %':>8}", flush=True)
    print("-" * 35, flush=True)
    for i in range(min(15, len(targets))):
        err = abs(targets[i] - preds[i]) / targets[i] * 100
        print(f"{targets[i]:>10.1f} | {preds[i]:>10.1f} | {err:>7.2f}%", flush=True)


if __name__ == "__main__":
    main()
