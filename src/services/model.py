"""
Neural Network Models for Load Forecasting

Provides LSTM-based models for time series prediction.

Author: Load Forecasting Team
"""

import torch
import torch.nn as nn
from typing import List, Optional


class LSTMForecaster(nn.Module):
    """
    LSTM-based model for load forecasting.

    Architecture:
    - Multiple LSTM layers
    - Dropout for regularization
    - Fully connected output layer
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False
    ):
        """
        Initialize LSTM model.

        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units in LSTM
            num_layers: Number of LSTM layers
            dropout: Dropout rate between layers
            bidirectional: Whether to use bidirectional LSTM
        """
        super().__init__()

        self.input_size = input_size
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

        # Output layer
        fc_input_size = hidden_size * self.num_directions
        self.fc = nn.Linear(fc_input_size, 1)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, sequence_length, input_size)

        Returns:
            Output tensor of shape (batch, 1)
        """
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Take output from last time step
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            last_output = torch.cat([
                lstm_out[:, -1, :self.hidden_size],
                lstm_out[:, 0, self.hidden_size:]
            ], dim=1)
        else:
            last_output = lstm_out[:, -1, :]

        # Apply dropout and FC layer
        out = self.dropout(last_output)
        out = self.fc(out)

        return out.squeeze(-1)


class ImprovedLSTM(nn.Module):
    """
    Improved LSTM model with attention and layer normalization.

    Architecture:
    - Bidirectional LSTM layers
    - Layer normalization
    - Attention mechanism
    - Multi-layer fully connected output
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True
    ):
        """
        Initialize Improved LSTM model.

        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units in LSTM
            num_layers: Number of LSTM layers
            dropout: Dropout rate between layers
            bidirectional: Whether to use bidirectional LSTM
        """
        super().__init__()

        self.input_size = input_size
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

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )

        # Output layers (multi-layer FC)
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, sequence_length, input_size)

        Returns:
            Output tensor of shape (batch,)
        """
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


class MLPForecaster(nn.Module):
    """
    Multi-Layer Perceptron for load forecasting.

    Flattens the sequence and uses dense layers.
    Simpler alternative to LSTM.
    """

    def __init__(
        self,
        input_size: int,
        sequence_length: int,
        hidden_sizes: List[int] = [128, 64],
        dropout: float = 0.2
    ):
        """
        Initialize MLP model.

        Args:
            input_size: Number of input features per time step
            sequence_length: Number of time steps
            hidden_sizes: List of hidden layer sizes
            dropout: Dropout rate
        """
        super().__init__()

        self.input_size = input_size
        self.sequence_length = sequence_length

        # Build layers
        layers = []
        in_features = input_size * sequence_length

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(in_features, hidden_size),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_size),
                nn.Dropout(dropout)
            ])
            in_features = hidden_size

        # Output layer
        layers.append(nn.Linear(in_features, 1))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, sequence_length, input_size)

        Returns:
            Output tensor of shape (batch,)
        """
        # Flatten sequence
        batch_size = x.size(0)
        x = x.view(batch_size, -1)

        # Forward through MLP
        out = self.model(x)

        return out.squeeze(-1)


def create_model(
    model_type: str,
    input_size: int,
    sequence_length: int,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    bidirectional: bool = False
) -> nn.Module:
    """
    Factory function to create model.

    Args:
        model_type: "lstm", "improved_lstm", or "mlp"
        input_size: Number of input features
        sequence_length: Sequence length for MLP
        hidden_size: Hidden layer size
        num_layers: Number of layers
        dropout: Dropout rate
        bidirectional: Whether to use bidirectional LSTM

    Returns:
        PyTorch model
    """
    if model_type.lower() == "lstm":
        return LSTMForecaster(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional
        )
    elif model_type.lower() == "improved_lstm":
        return ImprovedLSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional
        )
    elif model_type.lower() == "mlp":
        return MLPForecaster(
            input_size=input_size,
            sequence_length=sequence_length,
            hidden_sizes=[hidden_size] * num_layers,
            dropout=dropout
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
