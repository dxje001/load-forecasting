"""
Inference Service for Load Forecasting

Handles model loading and prediction generation.

Author: Load Forecasting Team
"""

import os
from datetime import datetime, timedelta
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
import torch

from database import session_scope, Forecast, LoadData, WeatherData
from .model import create_model, ImprovedLSTM
from .preprocessing_service import DataPreprocessor
from .training_service import TrainingConfig
from utils import get_logger

logger = get_logger("inference")


class InferenceService:
    """
    Service for generating load forecasts.

    Handles:
    - Model loading
    - Feature preparation
    - Prediction generation
    - Forecast storage and export
    """

    def __init__(self, models_dir: str = None, exports_dir: str = None):
        """
        Initialize inference service.

        Args:
            models_dir: Directory with trained models
            exports_dir: Directory for CSV exports
        """
        if models_dir is None:
            models_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "models"
            )
        if exports_dir is None:
            exports_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "exports"
            )

        self.models_dir = models_dir
        self.exports_dir = exports_dir
        os.makedirs(exports_dir, exist_ok=True)

        self.model = None
        self.preprocessor = None
        self.config = None
        self.device = torch.device("cpu")

    def list_available_models(self) -> List[str]:
        """List available model files."""
        if not os.path.exists(self.models_dir):
            return []

        models = [f for f in os.listdir(self.models_dir) if f.endswith('.pt')]
        return sorted(models, reverse=True)  # Most recent first

    def load_model(self, model_name: str):
        """
        Load model and associated scalers.

        Args:
            model_name: Model filename (e.g., "model_20240101_120000.pt")
        """
        model_path = os.path.join(self.models_dir, model_name)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        # Load model checkpoint
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        # Detect model type from state dict keys
        state_dict_keys = list(checkpoint["model_state_dict"].keys())
        is_improved_lstm = any("layer_norm" in k or "attention" in k for k in state_dict_keys)

        # Get config - may be dict or TrainingConfig-compatible
        config_data = checkpoint["config"]

        # Check for new model type flag
        model_type_flag = checkpoint.get("model_type", None)
        use_lag_features = checkpoint.get("use_lag_features", None)

        # Get input size
        input_size = checkpoint.get("input_size")
        if input_size is None:
            # Try to infer from model state dict
            first_layer_key = [k for k in state_dict_keys if "weight" in k][0]
            input_size = checkpoint["model_state_dict"][first_layer_key].shape[1]

        # Extract config values (handle both dict formats)
        hidden_size = config_data.get("hidden_size", 64)
        num_layers = config_data.get("num_layers", 2)
        sequence_length = config_data.get("sequence_length", 24)
        bidirectional = config_data.get("bidirectional", False)

        if is_improved_lstm:
            # Create ImprovedLSTM model directly
            logger.info("Detected ImprovedLSTM model architecture")
            self.model = ImprovedLSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=0,  # No dropout during inference
                bidirectional=bidirectional
            )
            # Store config as simple object with needed attributes
            self.config = type('Config', (), {
                'sequence_length': sequence_length,
                'hidden_size': hidden_size,
                'num_layers': num_layers,
                'bidirectional': bidirectional,
                'model_type': model_type_flag or 'improved_lstm',
                'use_lag_features': use_lag_features
            })()
        else:
            # Use TrainingConfig for standard models
            self.config = TrainingConfig(**config_data)
            self.model = create_model(
                model_type=self.config.model_type,
                input_size=input_size,
                sequence_length=self.config.sequence_length,
                hidden_size=self.config.hidden_size,
                num_layers=self.config.num_layers,
                dropout=0,  # No dropout during inference
                bidirectional=getattr(self.config, 'bidirectional', False)
            )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.model = self.model.to(self.device)

        # Load preprocessor - try different naming conventions
        self.preprocessor = DataPreprocessor()
        preprocessor_loaded = False

        # Try new naming conventions first (model_weather_, model_full_)
        for prefix_map in [
            ('model_weather_', 'preprocessor_weather_'),
            ('model_full_', 'preprocessor_full_'),
            ('optimal_model_', 'optimal_preprocessor_')
        ]:
            if prefix_map[0] in model_name:
                preprocessor_name = model_name.replace(prefix_map[0], prefix_map[1]).replace('.pt', '.pkl')
                preprocessor_path = os.path.join(self.models_dir, preprocessor_name)
                if os.path.exists(preprocessor_path):
                    logger.info(f"Loading preprocessor: {preprocessor_path}")
                    self._load_advanced_preprocessor(preprocessor_path)
                    preprocessor_loaded = True
                    break

        if not preprocessor_loaded:
            # Try standard scaler path
            scaler_path = model_path.replace('.pt', '')
            try:
                self.preprocessor.load_scalers(scaler_path)
            except Exception as e:
                logger.warning(f"Could not load standard scalers: {e}")

        # Store feature columns from checkpoint if available
        if 'feature_columns' in checkpoint and not self.preprocessor.feature_columns:
            self.preprocessor.feature_columns = checkpoint['feature_columns']

        logger.info(f"Loaded model: {model_name}")
        if model_type_flag:
            logger.info(f"Model type: {model_type_flag}, use_lag_features: {use_lag_features}")

    def _load_advanced_preprocessor(self, preprocessor_path: str):
        """Load preprocessor from AdvancedPreprocessor pickle file."""
        import pickle

        with open(preprocessor_path, 'rb') as f:
            data = pickle.load(f)

        # Map AdvancedPreprocessor data to DataPreprocessor
        self.preprocessor.feature_scaler = data.get('feature_scaler')
        self.preprocessor.target_scaler = data.get('target_scaler')
        self.preprocessor.feature_columns = data.get('feature_columns', [])

        logger.info(f"Loaded scalers from {preprocessor_path}")

    def _prepare_features_for_date(
        self,
        target_date: datetime,
        sequence_length: int
    ) -> Optional[np.ndarray]:
        """
        Prepare feature sequence for a specific target datetime.

        Args:
            target_date: Target datetime for prediction
            sequence_length: Number of historical hours needed

        Returns:
            Feature array of shape (sequence_length, n_features) or None if data unavailable
        """
        # We need historical data from (target_date - sequence_length hours) to target_date
        start_date = target_date - timedelta(hours=sequence_length)

        with session_scope() as session:
            # Get weather data for the sequence period
            weather_records = session.query(WeatherData).filter(
                WeatherData.datetime >= start_date,
                WeatherData.datetime < target_date
            ).order_by(WeatherData.datetime).all()

            if len(weather_records) < sequence_length:
                logger.warning(
                    f"Insufficient weather data for {target_date}: "
                    f"got {len(weather_records)}, need {sequence_length}"
                )
                return None

            # Build feature dataframe
            df = pd.DataFrame([{
                "datetime": r.datetime,
                "temp": r.temp,
                "feelslike": r.feelslike,
                "humidity": r.humidity,
                "dew": r.dew,
                "windspeed": r.windspeed,
                "cloudcover": r.cloudcover,
                "pressure": r.pressure
            } for r in weather_records[-sequence_length:]])

        # Handle missing values
        df = self.preprocessor.handle_weather_missing(df)

        # Add calendar features
        df = self.preprocessor.add_calendar_features(df)

        # Extract features in the same order as training
        feature_cols = self.preprocessor.feature_columns
        X = df[feature_cols].values.astype(np.float32)

        # Scale features
        X = self.preprocessor.feature_scaler.transform(X)

        return X

    def predict(
        self,
        start_date: datetime,
        num_days: int = 1
    ) -> pd.DataFrame:
        """
        Generate hourly forecasts for specified period.

        Args:
            start_date: Start date for forecasts
            num_days: Number of days to forecast (1-7)

        Returns:
            DataFrame with columns: datetime, predicted_load_mw
        """
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() first.")

        if num_days < 1 or num_days > 7:
            raise ValueError("num_days must be between 1 and 7")

        logger.info(f"Generating forecast: {start_date} for {num_days} days")

        # Generate hourly predictions
        predictions = []
        sequence_length = self.config.sequence_length

        # Start from midnight of start_date
        current_dt = datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0)
        end_dt = current_dt + timedelta(days=num_days)

        with torch.no_grad():
            while current_dt < end_dt:
                # Prepare features
                X = self._prepare_features_for_date(current_dt, sequence_length)

                if X is None:
                    logger.warning(f"Skipping {current_dt} - insufficient data")
                    current_dt += timedelta(hours=1)
                    continue

                # Convert to tensor
                X_tensor = torch.FloatTensor(X).unsqueeze(0).to(self.device)

                # Predict
                y_pred_scaled = self.model(X_tensor).cpu().numpy()

                # Inverse transform
                y_pred = self.preprocessor.inverse_transform_target(y_pred_scaled)

                predictions.append({
                    "datetime": current_dt,
                    "predicted_load_mw": float(y_pred[0])
                })

                current_dt += timedelta(hours=1)

        if not predictions:
            raise ValueError("No predictions generated - check data availability")

        df = pd.DataFrame(predictions)
        logger.info(f"Generated {len(df)} hourly predictions")

        return df

    def save_forecast_to_db(
        self,
        forecast_df: pd.DataFrame,
        model_name: str = None
    ) -> int:
        """
        Save forecasts to database.

        Args:
            forecast_df: DataFrame with datetime and predicted_load_mw columns
            model_name: Name of model used

        Returns:
            Number of records saved
        """
        with session_scope() as session:
            records = []
            for _, row in forecast_df.iterrows():
                record = Forecast(
                    target_datetime=row["datetime"],
                    predicted_load_mw=row["predicted_load_mw"],
                    model_name=model_name
                )
                records.append(record)

            session.bulk_save_objects(records)

        logger.info(f"Saved {len(records)} forecasts to database")
        return len(records)

    def export_forecast_csv(
        self,
        forecast_df: pd.DataFrame,
        filename: str = None
    ) -> str:
        """
        Export forecast to CSV file.

        Args:
            forecast_df: DataFrame with forecasts
            filename: Optional filename (auto-generated if None)

        Returns:
            Path to exported CSV file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"prognoza_{timestamp}.csv"

        filepath = os.path.join(self.exports_dir, filename)

        # Prepare export dataframe with required columns
        export_df = pd.DataFrame({
            "Datum i vrijeme": forecast_df["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Prognozirano opterećenje": forecast_df["predicted_load_mw"].round(2)
        })

        export_df.to_csv(filepath, index=False, encoding="utf-8-sig")

        logger.info(f"Exported forecast to: {filepath}")
        return filepath

    def get_forecasts_from_db(
        self,
        start_date: datetime,
        end_date: datetime,
        latest_only: bool = True
    ) -> pd.DataFrame:
        """
        Retrieve forecasts from database.

        Args:
            start_date: Start of date range
            end_date: End of date range
            latest_only: If True, return only most recent forecast per datetime

        Returns:
            DataFrame with forecasts
        """
        with session_scope() as session:
            query = session.query(Forecast).filter(
                Forecast.target_datetime >= start_date,
                Forecast.target_datetime <= end_date
            ).order_by(Forecast.target_datetime, Forecast.created_at.desc())

            records = query.all()

            df = pd.DataFrame([{
                "datetime": r.target_datetime,
                "predicted_load_mw": r.predicted_load_mw,
                "actual_load_mw": r.actual_load_mw,
                "model_name": r.model_name,
                "created_at": r.created_at
            } for r in records])

        if df.empty:
            return df

        if latest_only:
            # Keep only the most recent forecast per target datetime
            df = df.sort_values("created_at", ascending=False)
            df = df.drop_duplicates(subset=["datetime"], keep="first")
            df = df.sort_values("datetime").reset_index(drop=True)

        return df

    def predict_from_weather_df(
        self,
        weather_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate forecasts from uploaded weather data.

        Args:
            weather_df: DataFrame with columns: datetime, temp, feelslike, humidity,
                       dew, windspeed, cloudcover, pressure (or similar weather columns)

        Returns:
            DataFrame with columns: datetime, predicted_load_mw
        """
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() first.")

        logger.info(f"Generating forecast from uploaded weather data: {len(weather_df)} records")

        # Ensure datetime is parsed
        weather_df = weather_df.copy()
        weather_df["datetime"] = pd.to_datetime(weather_df["datetime"])
        weather_df = weather_df.sort_values("datetime").reset_index(drop=True)

        # Handle missing values in weather
        weather_df = self.preprocessor.handle_weather_missing(weather_df)

        # Add all features that the model expects
        weather_df = self._add_all_features(weather_df)

        # Get feature columns from preprocessor
        feature_cols = self.preprocessor.feature_columns

        # Check which features are available
        available_cols = [c for c in feature_cols if c in weather_df.columns]
        missing_cols = [c for c in feature_cols if c not in weather_df.columns]

        if missing_cols:
            logger.warning(f"Missing columns (will use 0): {missing_cols}")
            for col in missing_cols:
                weather_df[col] = 0

        # Extract features in correct order
        X = weather_df[feature_cols].values.astype(np.float32)

        # Scale features
        X_scaled = self.preprocessor.feature_scaler.transform(X)

        # Create sequences
        sequence_length = self.config.sequence_length
        predictions = []

        if len(X_scaled) < sequence_length:
            raise ValueError(
                f"Need at least {sequence_length} hours of weather data, got {len(X_scaled)}"
            )

        with torch.no_grad():
            for i in range(sequence_length, len(X_scaled)):
                # Get sequence
                X_seq = X_scaled[i - sequence_length:i]
                X_tensor = torch.FloatTensor(X_seq).unsqueeze(0).to(self.device)

                # Predict
                y_pred_scaled = self.model(X_tensor).cpu().numpy()

                # Inverse transform
                y_pred = self.preprocessor.inverse_transform_target(y_pred_scaled)

                predictions.append({
                    "datetime": weather_df.iloc[i]["datetime"],
                    "predicted_load_mw": float(y_pred[0])
                })

        if not predictions:
            raise ValueError("No predictions generated")

        df = pd.DataFrame(predictions)
        logger.info(f"Generated {len(df)} predictions from uploaded weather data")

        return df

    def _add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all features needed for inference."""
        # Basic calendar features
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month'] = df['datetime'].dt.month
        df['day_of_year'] = df['datetime'].dt.dayofyear
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # Holiday detection (default to 0 if not available)
        df['is_holiday'] = 0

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

        # Temperature features (using feelslike if available, else temp)
        temp_col = 'feelslike' if 'feelslike' in df.columns else 'temp'
        if temp_col in df.columns:
            df['heating_degree'] = np.maximum(0, 18 - df[temp_col])
            df['cooling_degree'] = np.maximum(0, df[temp_col] - 24)
        else:
            df['heating_degree'] = 0
            df['cooling_degree'] = 0

        return df

    def calculate_mape(
        self,
        forecast_df: pd.DataFrame,
        actual_df: pd.DataFrame = None
    ) -> Optional[float]:
        """
        Calculate MAPE (Mean Absolute Percentage Error).

        Args:
            forecast_df: DataFrame with datetime and predicted_load_mw
            actual_df: DataFrame with datetime and actual values (optional)
                       If None, tries to get from database

        Returns:
            MAPE value or None if no actuals available
        """
        if actual_df is None:
            # Try to get actuals from Load table
            min_dt = forecast_df["datetime"].min()
            max_dt = forecast_df["datetime"].max()

            with session_scope() as session:
                records = session.query(LoadData).filter(
                    LoadData.datetime >= min_dt,
                    LoadData.datetime <= max_dt
                ).all()

                if not records:
                    logger.info("No actual values available for MAPE calculation")
                    return None

                actual_df = pd.DataFrame([{
                    "datetime": r.datetime,
                    "actual_load_mw": r.load_mw
                } for r in records])

        # Merge forecast and actual - use suffixes to handle column name conflicts
        merged = pd.merge(
            forecast_df[["datetime", "predicted_load_mw"]],
            actual_df[["datetime", "actual_load_mw"]],
            on="datetime",
            how="inner"
        )

        if merged.empty:
            return None

        # Calculate MAPE
        actual = merged["actual_load_mw"].values
        predicted = merged["predicted_load_mw"].values

        # Avoid division by zero
        mask = actual != 0
        if not mask.any():
            return None

        mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100

        logger.info(f"MAPE calculated: {mape:.2f}% on {mask.sum()} samples")

        return mape
