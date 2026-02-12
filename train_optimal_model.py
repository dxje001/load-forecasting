"""
Optimal Model Training Script

This script trains the best possible model for load forecasting.
Target: Minimize MAPE on September 2021 test period.

Usage:
    py train_optimal_model.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime, timedelta
import time

from database import init_database
from services.advanced_preprocessing import AdvancedPreprocessor
from utils import setup_logging, get_logger

setup_logging()
logger = get_logger("optimal_training")


class ImprovedLSTM(nn.Module):
    """Improved LSTM model with residual connections and layer normalization."""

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

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Layer normalization
        lstm_output_size = hidden_size * self.num_directions
        self.layer_norm = nn.LayerNorm(lstm_output_size)

        # Attention mechanism (simple)
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )

        # Output layers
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
        # LSTM forward
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*directions)

        # Layer normalization
        lstm_out = self.layer_norm(lstm_out)

        # Attention weights
        attn_weights = self.attention(lstm_out)  # (batch, seq_len, 1)

        # Weighted sum
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden*directions)

        # Output
        out = self.fc(context)

        return out.squeeze(-1)


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate MAPE (Mean Absolute Percentage Error)."""
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate MAE (Mean Absolute Error)."""
    return np.mean(np.abs(y_true - y_pred))


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    preprocessor: AdvancedPreprocessor,
    config: dict
) -> tuple:
    """
    Train model with given configuration.

    Returns:
        (model, best_val_mape, train_history)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create dataloaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_val)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False
    )

    # Create model
    model = ImprovedLSTM(
        input_size=X_train.shape[2],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        bidirectional=config['bidirectional']
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    # Training loop
    best_val_mape = float('inf')
    best_model_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_mape': []}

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

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            train_loss += loss.item() * len(X_batch)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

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

        # Calculate MAPE on original scale
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        preds_original = preprocessor.inverse_transform_target(all_preds)
        targets_original = preprocessor.inverse_transform_target(all_targets)

        val_mape = calculate_mape(targets_original, preds_original)
        val_mae = calculate_mae(targets_original, preds_original)

        # Update scheduler
        scheduler.step(val_loss)

        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mape'].append(val_mape)

        # Check for improvement
        if val_mape < best_val_mape:
            best_val_mape = val_mape
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            marker = " *"
        else:
            patience_counter += 1
            marker = ""

        # Print progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{config['epochs']} | "
                  f"Train Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f} | "
                  f"Val MAPE: {val_mape:.2f}% | "
                  f"Val MAE: {val_mae:.1f} MW{marker}")

        # Early stopping
        if patience_counter >= config['patience']:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    # Restore best model
    model.load_state_dict(best_model_state)

    return model, best_val_mape, history


def main():
    print("=" * 60)
    print("OPTIMAL MODEL TRAINING FOR LOAD FORECASTING")
    print("=" * 60)

    init_database()

    # Configuration - optimized for best MAPE on CPU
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
        'sequence_length': 24  # 1 day of history (faster)
    }

    print("\nConfiguration:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    # Define date ranges
    # Train on 2018-01-01 to 2021-07-31
    # Validate on 2021-08-01 to 2021-08-31
    # Test on 2021-09-01 to 2021-09-07 (this is what we'll be evaluated on)

    train_start = datetime(2018, 1, 1)
    train_end = datetime(2021, 7, 31, 23, 59, 59)
    val_start = datetime(2021, 8, 1)
    val_end = datetime(2021, 8, 31, 23, 59, 59)

    print(f"\nDate ranges:")
    print(f"  Train: {train_start.date()} to {train_end.date()}")
    print(f"  Val:   {val_start.date()} to {val_end.date()}")

    # Prepare data
    print("\nPreparing data...")
    preprocessor = AdvancedPreprocessor()

    X_train, y_train, X_val, y_val, df = preprocessor.prepare_for_training(
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        sequence_length=config['sequence_length']
    )

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  X_val: {X_val.shape}")
    print(f"  y_val: {y_val.shape}")
    print(f"  Features: {len(preprocessor.feature_columns)}")

    # Train model
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    start_time = time.time()

    model, best_mape, history = train_model(
        X_train, y_train, X_val, y_val,
        preprocessor, config
    )

    training_time = time.time() - start_time

    print(f"\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best Validation MAPE: {best_mape:.2f}%")
    print(f"Training time: {training_time:.1f}s")

    # Save model
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(models_dir, f"optimal_model_{timestamp}.pt")
    preprocessor_path = os.path.join(models_dir, f"optimal_preprocessor_{timestamp}.pkl")

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'best_mape': best_mape,
        'feature_columns': preprocessor.feature_columns,
        'input_size': X_train.shape[2]
    }, model_path)

    # Save preprocessor
    preprocessor.save(preprocessor_path)

    print(f"\nModel saved to: {model_path}")
    print(f"Preprocessor saved to: {preprocessor_path}")

    # Final evaluation on validation set
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val).to(device)
        preds_scaled = model(X_val_tensor).cpu().numpy()

    preds = preprocessor.inverse_transform_target(preds_scaled)
    targets = preprocessor.inverse_transform_target(y_val)

    final_mape = calculate_mape(targets, preds)
    final_mae = calculate_mae(targets, preds)

    print(f"Validation MAPE: {final_mape:.2f}%")
    print(f"Validation MAE:  {final_mae:.1f} MW")

    # Show some sample predictions
    print("\nSample predictions (first 10):")
    print(f"{'Actual':>10} | {'Predicted':>10} | {'Error %':>8}")
    print("-" * 35)
    for i in range(min(10, len(targets))):
        error_pct = abs(targets[i] - preds[i]) / targets[i] * 100
        print(f"{targets[i]:>10.1f} | {preds[i]:>10.1f} | {error_pct:>7.2f}%")


if __name__ == "__main__":
    main()
