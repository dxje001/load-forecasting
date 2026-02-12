"""
Advanced Data Preprocessing for Load Forecasting

Enhanced feature engineering for optimal MAPE performance:
- Lag features (load from previous hours/days)
- Rolling statistics (mean, std over windows)
- Cyclical encoding for time features
- Temperature interactions
- Holiday proximity features

Author: Load Forecasting Team
"""

import os
import pickle
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Dict

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from database import session_scope, LoadData, WeatherData, Holiday
from utils import get_logger

logger = get_logger("advanced_preprocessing")


class AdvancedPreprocessor:
    """
    Advanced preprocessor with enhanced feature engineering.
    Designed for minimal MAPE on load forecasting.
    """

    def __init__(self):
        self.feature_scaler = None
        self.target_scaler = None
        self.feature_columns = None
        self._holidays = None
        self._holiday_dates = None

    def load_all_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, set]:
        """Load all data from database."""
        with session_scope() as session:
            load_data = [{
                'datetime': r.datetime,
                'load_mw': r.load_mw
            } for r in session.query(LoadData).order_by(LoadData.datetime).all()]

            weather_data = [{
                'datetime': r.datetime,
                'temp': r.temp,
                'feelslike': r.feelslike,
                'humidity': r.humidity,
                'dew': r.dew,
                'windspeed': r.windspeed,
                'cloudcover': r.cloudcover,
                'pressure': r.pressure
            } for r in session.query(WeatherData).order_by(WeatherData.datetime).all()]

            holiday_dates = set(h.date.date() for h in session.query(Holiday).all())

        load_df = pd.DataFrame(load_data)
        weather_df = pd.DataFrame(weather_data)

        return load_df, weather_df, holiday_dates

    def create_lag_features(self, df: pd.DataFrame, col: str, lags: List[int]) -> pd.DataFrame:
        """
        Create lag features for a column.

        Args:
            df: DataFrame (must be sorted by datetime)
            col: Column name to create lags for
            lags: List of lag values in hours

        Returns:
            DataFrame with lag columns added
        """
        df = df.copy()
        for lag in lags:
            df[f'{col}_lag_{lag}h'] = df[col].shift(lag)
        return df

    def create_rolling_features(
        self,
        df: pd.DataFrame,
        col: str,
        windows: List[int]
    ) -> pd.DataFrame:
        """
        Create rolling statistics (mean, std, min, max).

        Args:
            df: DataFrame (must be sorted by datetime)
            col: Column name
            windows: List of window sizes in hours

        Returns:
            DataFrame with rolling features
        """
        df = df.copy()
        for window in windows:
            df[f'{col}_roll_mean_{window}h'] = df[col].rolling(window, min_periods=1).mean()
            df[f'{col}_roll_std_{window}h'] = df[col].rolling(window, min_periods=1).std()
        return df

    def create_cyclical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create cyclical encoding for time features using sin/cos.
        This helps the model understand that hour 23 is close to hour 0.
        """
        df = df.copy()
        dt = pd.to_datetime(df['datetime'])

        # Hour of day (0-23)
        hour = dt.dt.hour
        df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * hour / 24)

        # Day of week (0-6)
        dow = dt.dt.dayofweek
        df['dow_sin'] = np.sin(2 * np.pi * dow / 7)
        df['dow_cos'] = np.cos(2 * np.pi * dow / 7)

        # Month (1-12)
        month = dt.dt.month
        df['month_sin'] = np.sin(2 * np.pi * (month - 1) / 12)
        df['month_cos'] = np.cos(2 * np.pi * (month - 1) / 12)

        # Day of year (1-366)
        doy = dt.dt.dayofyear
        df['doy_sin'] = np.sin(2 * np.pi * doy / 366)
        df['doy_cos'] = np.cos(2 * np.pi * doy / 366)

        return df

    def create_calendar_features(self, df: pd.DataFrame, holiday_dates: set) -> pd.DataFrame:
        """Create calendar-based features."""
        df = df.copy()
        dt = pd.to_datetime(df['datetime'])

        df['hour'] = dt.dt.hour
        df['dayofweek'] = dt.dt.dayofweek
        df['month'] = dt.dt.month
        df['is_weekend'] = (dt.dt.dayofweek >= 5).astype(int)

        # Is working day (not weekend and not holiday)
        df['date'] = dt.dt.date
        df['is_holiday'] = df['date'].isin(holiday_dates).astype(int)
        df['is_workday'] = ((df['is_weekend'] == 0) & (df['is_holiday'] == 0)).astype(int)

        # Time of day categories
        df['is_morning'] = ((df['hour'] >= 6) & (df['hour'] < 10)).astype(int)
        df['is_daytime'] = ((df['hour'] >= 10) & (df['hour'] < 18)).astype(int)
        df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] < 6)).astype(int)

        df = df.drop(columns=['date'])

        return df

    def create_temperature_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create temperature-related features."""
        df = df.copy()

        # Fill missing weather values
        weather_cols = ['temp', 'feelslike', 'humidity', 'dew', 'windspeed', 'cloudcover', 'pressure']
        for col in weather_cols:
            if col in df.columns:
                df[col] = df[col].interpolate(method='linear', limit_direction='both')
                df[col] = df[col].fillna(df[col].mean())

        # Temperature deviation from comfortable (65F)
        if 'temp' in df.columns:
            df['temp_deviation'] = np.abs(df['temp'] - 65)

        # Feels like deviation
        if 'feelslike' in df.columns:
            df['feelslike_deviation'] = np.abs(df['feelslike'] - 65)

        # Heating/Cooling degree
        if 'temp' in df.columns:
            df['heating_degree'] = np.maximum(65 - df['temp'], 0)
            df['cooling_degree'] = np.maximum(df['temp'] - 65, 0)

        # Temperature change from previous hour
        if 'temp' in df.columns:
            df['temp_change_1h'] = df['temp'].diff()
            df['temp_change_1h'] = df['temp_change_1h'].fillna(0)

        return df

    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features."""
        df = df.copy()

        # Temperature * time of day interactions
        if 'feelslike' in df.columns:
            df['feelslike_x_daytime'] = df['feelslike'] * df.get('is_daytime', 0)
            df['feelslike_x_workday'] = df['feelslike'] * df.get('is_workday', 0)

        # Hour * workday interaction
        df['hour_x_workday'] = df['hour'] * df.get('is_workday', 0)

        return df

    def prepare_dataset(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        include_lag_features: bool = True,
        exclude_holidays: bool = True
    ) -> pd.DataFrame:
        """
        Prepare full dataset with all features.

        Args:
            start_date: Filter start
            end_date: Filter end
            include_lag_features: Whether to include lag features
            exclude_holidays: Whether to exclude holiday dates

        Returns:
            DataFrame with all features
        """
        logger.info("Loading data from database...")
        load_df, weather_df, holiday_dates = self.load_all_data()
        self._holiday_dates = holiday_dates

        # Merge load and weather
        df = pd.merge(load_df, weather_df, on='datetime', how='inner')
        df = df.sort_values('datetime').reset_index(drop=True)

        logger.info(f"Merged dataset: {len(df)} records")

        # Create all features
        logger.info("Creating features...")

        # Calendar features first (needed for other features)
        df = self.create_calendar_features(df, holiday_dates)

        # Temperature features
        df = self.create_temperature_features(df)

        # Cyclical encoding
        df = self.create_cyclical_features(df)

        # Lag features for load (crucial for forecasting)
        if include_lag_features:
            # Recent lags
            df = self.create_lag_features(df, 'load_mw', [1, 2, 3, 6, 12, 24])
            # Same hour previous days
            df = self.create_lag_features(df, 'load_mw', [24*1, 24*2, 24*7])  # 1 day, 2 days, 1 week ago

            # Rolling statistics for load
            df = self.create_rolling_features(df, 'load_mw', [6, 12, 24])

            # Temperature lags
            df = self.create_lag_features(df, 'feelslike', [1, 3, 6, 24])

        # Interaction features
        df = self.create_interaction_features(df)

        # Filter date range
        if start_date:
            df = df[df['datetime'] >= start_date]
        if end_date:
            df = df[df['datetime'] <= end_date]

        # Exclude holidays if requested
        if exclude_holidays:
            df['date_only'] = pd.to_datetime(df['datetime']).dt.date
            before = len(df)
            df = df[~df['date_only'].isin(holiday_dates)]
            after = len(df)
            logger.info(f"Excluded {before - after} holiday records")
            df = df.drop(columns=['date_only'])

        # Drop rows with NaN (due to lag features)
        before = len(df)
        df = df.dropna()
        after = len(df)
        if before - after > 0:
            logger.info(f"Dropped {before - after} rows with NaN values")

        df = df.reset_index(drop=True)

        logger.info(f"Final dataset: {len(df)} records, {len(df.columns)} columns")

        return df

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns (excluding datetime and target)."""
        exclude_cols = ['datetime', 'load_mw', 'is_holiday']
        return [c for c in df.columns if c not in exclude_cols]

    def prepare_for_training(
        self,
        train_start: datetime,
        train_end: datetime,
        val_start: datetime,
        val_end: datetime,
        sequence_length: int = 24
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Prepare train and validation datasets.

        Returns:
            X_train, y_train, X_val, y_val, full_df
        """
        # Get full dataset (need data before train_start for lag features)
        buffer_days = 7  # Need data for lag features
        buffer_start = train_start - timedelta(days=buffer_days)

        df = self.prepare_dataset(
            start_date=buffer_start,
            end_date=val_end,
            include_lag_features=True,
            exclude_holidays=True
        )

        # Get feature columns
        feature_cols = self.get_feature_columns(df)
        self.feature_columns = feature_cols

        logger.info(f"Using {len(feature_cols)} features")

        # Split into train and validation
        train_mask = (df['datetime'] >= train_start) & (df['datetime'] <= train_end)
        val_mask = (df['datetime'] >= val_start) & (df['datetime'] <= val_end)

        train_df = df[train_mask].reset_index(drop=True)
        val_df = df[val_mask].reset_index(drop=True)

        logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}")

        # Extract features and target
        X_train = train_df[feature_cols].values.astype(np.float32)
        y_train = train_df['load_mw'].values.astype(np.float32)

        X_val = val_df[feature_cols].values.astype(np.float32)
        y_val = val_df['load_mw'].values.astype(np.float32)

        # Scale features
        self.feature_scaler = StandardScaler()
        X_train = self.feature_scaler.fit_transform(X_train)
        X_val = self.feature_scaler.transform(X_val)

        # Scale target
        self.target_scaler = StandardScaler()
        y_train = self.target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_val = self.target_scaler.transform(y_val.reshape(-1, 1)).flatten()

        # Create sequences for LSTM
        X_train_seq, y_train_seq = self._create_sequences(X_train, y_train, sequence_length)
        X_val_seq, y_val_seq = self._create_sequences(X_val, y_val, sequence_length)

        logger.info(f"Train sequences: {X_train_seq.shape}, Val sequences: {X_val_seq.shape}")

        return X_train_seq, y_train_seq, X_val_seq, y_val_seq, df

    def _create_sequences(
        self,
        X: np.ndarray,
        y: np.ndarray,
        seq_len: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM."""
        X_seq, y_seq = [], []
        for i in range(seq_len, len(X)):
            X_seq.append(X[i - seq_len:i])
            y_seq.append(y[i])
        return np.array(X_seq), np.array(y_seq)

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Inverse transform target values."""
        return self.target_scaler.inverse_transform(y_scaled.reshape(-1, 1)).flatten()

    def save(self, path: str):
        """Save preprocessor state."""
        data = {
            'feature_scaler': self.feature_scaler,
            'target_scaler': self.target_scaler,
            'feature_columns': self.feature_columns,
            'holiday_dates': self._holiday_dates
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Saved preprocessor to {path}")

    def load(self, path: str):
        """Load preprocessor state."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.feature_scaler = data['feature_scaler']
        self.target_scaler = data['target_scaler']
        self.feature_columns = data['feature_columns']
        self._holiday_dates = data.get('holiday_dates', set())
        logger.info(f"Loaded preprocessor from {path}")
