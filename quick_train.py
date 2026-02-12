"""Quick training script using existing TrainingService."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
# Unbuffered output
sys.stdout.reconfigure(line_buffering=True)

from datetime import datetime
from database import init_database
from services import TrainingService, TrainingConfig
from utils import setup_logging

setup_logging()

def main():
    print("Initializing...", flush=True)
    init_database()

    # Optimized config for good MAPE
    config = TrainingConfig(
        model_type="lstm",
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        learning_rate=0.001,
        batch_size=64,
        epochs=50,
        sequence_length=24,
        validation_split=0.1,  # Use more for training
        early_stopping_patience=10,
        device="cpu"
    )

    print(f"Config: {config.to_dict()}", flush=True)

    # Train on full available data (2018-2021)
    train_start = datetime(2018, 1, 1)
    train_end = datetime(2021, 8, 31, 23, 59, 59)

    print(f"Training period: {train_start.date()} to {train_end.date()}", flush=True)

    service = TrainingService()

    def progress(epoch, total, train_loss, val_loss):
        print(f"Epoch {epoch}/{total} - Train: {train_loss:.6f}, Val: {val_loss:.6f}", flush=True)

    print("Starting training...", flush=True)
    result = service.train(
        start_date=train_start,
        end_date=train_end,
        config=config,
        progress_callback=progress
    )

    print(f"\n{'='*50}", flush=True)
    print(f"TRAINING COMPLETE", flush=True)
    print(f"Model saved: {result.model_path}", flush=True)
    print(f"Best val loss: {result.best_val_loss:.6f}", flush=True)
    print(f"Training time: {result.training_time:.1f}s", flush=True)
    print(f"Epochs trained: {result.epochs_trained}", flush=True)

if __name__ == "__main__":
    main()
