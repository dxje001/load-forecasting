"""
Training Service for Load Forecasting

Handles model training, validation, and saving.

Author: Load Forecasting Team
"""

import os
import json
import time
from datetime import datetime
from typing import Optional, Tuple, Callable, Dict, Any
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from database import session_scope, TrainingRun
from .model import create_model, LSTMForecaster
from .preprocessing_service import DataPreprocessor
from utils import get_logger

logger = get_logger("training")


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    model_type: str = "lstm"
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 100
    sequence_length: int = 24
    validation_split: float = 0.2
    early_stopping_patience: int = 10
    device: str = "auto"  # "auto", "cuda", or "cpu"
    bidirectional: bool = False  # For bidirectional LSTM models
    weight_decay: float = 0.0  # L2 regularization
    patience: int = 10  # Early stopping patience (alias)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingResult:
    """Results from training."""
    model_path: str
    scaler_path: str
    final_train_loss: float
    final_val_loss: float
    best_val_loss: float
    training_time: float
    epochs_trained: int
    config: TrainingConfig


class TrainingService:
    """
    Service for training load forecasting models.

    Handles:
    - Data preparation
    - Model training with validation
    - Early stopping
    - Model and scaler persistence
    """

    def __init__(self, models_dir: str = None):
        """
        Initialize training service.

        Args:
            models_dir: Directory to save models
        """
        if models_dir is None:
            models_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "models"
            )
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)

        self.preprocessor = DataPreprocessor()
        self.device = None
        self.model = None

    def _get_device(self, device_config: str) -> torch.device:
        """Get device for training."""
        if device_config == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_config)

    def _create_dataloaders(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_split: float,
        batch_size: int
    ) -> Tuple[DataLoader, DataLoader]:
        """Create train and validation dataloaders."""
        # Split data
        n_samples = len(X)
        n_val = int(n_samples * validation_split)
        n_train = n_samples - n_val

        # Convert to tensors
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y)

        # Create datasets
        train_dataset = TensorDataset(X_tensor[:n_train], y_tensor[:n_train])
        val_dataset = TensorDataset(X_tensor[n_train:], y_tensor[n_train:])

        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        logger.info(f"Train samples: {n_train}, Val samples: {n_val}")

        return train_loader, val_loader

    def _train_epoch(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device
    ) -> float:
        """Train for one epoch."""
        model.train()
        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(X_batch)

        return total_loss / len(train_loader.dataset)

    def _validate(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device
    ) -> float:
        """Validate model."""
        model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                total_loss += loss.item() * len(X_batch)

        return total_loss / len(val_loader.dataset)

    def train(
        self,
        start_date: datetime,
        end_date: datetime,
        config: TrainingConfig,
        progress_callback: Optional[Callable[[int, int, float, float], None]] = None
    ) -> TrainingResult:
        """
        Train model on specified date range.

        Args:
            start_date: Training data start date
            end_date: Training data end date
            config: Training configuration
            progress_callback: Optional callback(epoch, total_epochs, train_loss, val_loss)

        Returns:
            TrainingResult with model path and metrics
        """
        start_time = time.time()
        logger.info(f"Starting training: {start_date} to {end_date}")
        logger.info(f"Config: {config.to_dict()}")

        # Create training run record
        training_run_id = self._create_training_run(start_date, end_date, config)

        try:
            # Preprocess data
            X, y, df = self.preprocessor.preprocess_for_training(
                start_date=start_date,
                end_date=end_date,
                exclude_holidays=True,
                sequence_length=config.sequence_length
            )

            # Setup device
            self.device = self._get_device(config.device)
            logger.info(f"Using device: {self.device}")

            # Create dataloaders
            train_loader, val_loader = self._create_dataloaders(
                X, y, config.validation_split, config.batch_size
            )

            # Create model
            input_size = X.shape[2]
            self.model = create_model(
                model_type=config.model_type,
                input_size=input_size,
                sequence_length=config.sequence_length,
                hidden_size=config.hidden_size,
                num_layers=config.num_layers,
                dropout=config.dropout
            )
            self.model = self.model.to(self.device)

            logger.info(f"Model created: {type(self.model).__name__}")

            # Setup training
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=config.learning_rate
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=5
            )

            # Training loop
            best_val_loss = float('inf')
            epochs_without_improvement = 0
            train_losses = []
            val_losses = []

            for epoch in range(config.epochs):
                train_loss = self._train_epoch(
                    self.model, train_loader, criterion, optimizer, self.device
                )
                val_loss = self._validate(
                    self.model, val_loader, criterion, self.device
                )

                train_losses.append(train_loss)
                val_losses.append(val_loss)

                scheduler.step(val_loss)

                # Check for improvement
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_without_improvement = 0
                    best_model_state = self.model.state_dict().copy()
                else:
                    epochs_without_improvement += 1

                # Progress callback
                if progress_callback:
                    progress_callback(epoch + 1, config.epochs, train_loss, val_loss)

                # Log every 10 epochs
                if (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch {epoch + 1}/{config.epochs} - "
                        f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}"
                    )

                # Early stopping
                if epochs_without_improvement >= config.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

            # Restore best model
            self.model.load_state_dict(best_model_state)

            # Save model and scalers
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"model_{timestamp}"
            model_path = os.path.join(self.models_dir, f"{model_name}.pt")
            scaler_path = os.path.join(self.models_dir, model_name)

            self._save_model(model_path, config)
            self.preprocessor.save_scalers(scaler_path)

            # Calculate training time
            training_time = time.time() - start_time

            # Update training run record
            self._update_training_run(
                training_run_id,
                status="completed",
                model_path=model_path,
                final_train_loss=train_losses[-1],
                final_val_loss=val_losses[-1],
                best_val_loss=best_val_loss,
                training_time=training_time
            )

            result = TrainingResult(
                model_path=model_path,
                scaler_path=f"{scaler_path}_scalers.pkl",
                final_train_loss=train_losses[-1],
                final_val_loss=val_losses[-1],
                best_val_loss=best_val_loss,
                training_time=training_time,
                epochs_trained=len(train_losses),
                config=config
            )

            logger.info(f"Training completed in {training_time:.2f}s")
            logger.info(f"Best validation loss: {best_val_loss:.6f}")
            logger.info(f"Model saved to: {model_path}")

            return result

        except Exception as e:
            self._update_training_run(
                training_run_id,
                status="failed",
                error_message=str(e)
            )
            logger.error(f"Training failed: {e}")
            raise

    def _save_model(self, path: str, config: TrainingConfig):
        """Save model with config."""
        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "config": config.to_dict(),
            "model_class": type(self.model).__name__,
            "input_size": self.model.input_size if hasattr(self.model, 'input_size') else None,
        }
        torch.save(save_dict, path)

    def load_model(self, path: str) -> nn.Module:
        """Load model from path."""
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)

        config = TrainingConfig(**checkpoint["config"])
        input_size = checkpoint.get("input_size", 12)

        model = create_model(
            model_type=config.model_type,
            input_size=input_size,
            sequence_length=config.sequence_length,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        self.model = model
        logger.info(f"Loaded model from {path}")

        return model

    def _create_training_run(
        self,
        start_date: datetime,
        end_date: datetime,
        config: TrainingConfig
    ) -> int:
        """Create training run record in database."""
        with session_scope() as session:
            run = TrainingRun(
                train_start_date=start_date,
                train_end_date=end_date,
                hyperparameters=json.dumps(config.to_dict()),
                status="running"
            )
            session.add(run)
            session.flush()
            run_id = run.id

        return run_id

    def _update_training_run(
        self,
        run_id: int,
        status: str,
        model_path: str = None,
        final_train_loss: float = None,
        final_val_loss: float = None,
        best_val_loss: float = None,
        training_time: float = None,
        error_message: str = None
    ):
        """Update training run record."""
        with session_scope() as session:
            run = session.query(TrainingRun).filter_by(id=run_id).first()
            if run:
                run.status = status
                if model_path:
                    run.model_path = model_path
                if final_train_loss is not None:
                    run.final_train_loss = final_train_loss
                if final_val_loss is not None:
                    run.final_val_loss = final_val_loss
                if best_val_loss is not None:
                    run.best_val_loss = best_val_loss
                if training_time is not None:
                    run.training_time_seconds = training_time
                if error_message:
                    run.error_message = error_message
                if status in ["completed", "failed"]:
                    run.completed_at = datetime.utcnow()
