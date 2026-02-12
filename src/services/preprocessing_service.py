"""
Data Preprocessing Service for Load Forecasting Application

Handles:
- Outlier detection and removal for Load data
- Missing value imputation for Weather data
- Merging Load and Weather by datetime
- Calendar feature engineering (hour, day_of_week, month, is_weekend)
- Holiday exclusion for training set
- Feature scaling with save/load capability

Author: Load Forecasting Team
"""

import os
import pickle
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Dict, Any

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from database import session_scope, LoadData, WeatherData, Holiday
from utils import get_logger

logger = get_logger("preprocessing")


class DataPreprocessor:
    """
    Preprocessor for preparing training and inference data.

    Handles all data cleaning, feature engineering, and scaling operations.
    """

    # Weather features to use (subset of available columns)
    WEATHER_FEATURES = [
        "temp", "feelslike", "humidity", "dew",
        "windspeed", "cloudcover", "pressure"
    ]

    # Calendar features
    CALENDAR_FEATURES = [
        "hour", "day_of_week", "month", "is_weekend", "day_of_year"
    ]

    def __init__(self, scaler_type: str = "standard"):
        """
        Initialize preprocessor.

        Args:
            scaler_type: Type of scaler ("standard" or "minmax")
        """
        self.scaler_type = scaler_type
        self.feature_scaler = None
        self.target_scaler = None
        self.feature_columns = None
        self._holidays = None

    def load_data_from_db(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load Load and Weather data from database.

        Args:
            start_date: Optional start date filter
            end_date: Optional end date filter

        Returns:
            Tuple of (load_df, weather_df)
        """
        with session_scope() as session:
            # Query Load data
            load_query = session.query(LoadData)
            if start_date:
                load_query = load_query.filter(LoadData.datetime >= start_date)
            if end_date:
                load_query = load_query.filter(LoadData.datetime <= end_date)

            load_records = load_query.order_by(LoadData.datetime).all()
            load_df = pd.DataFrame([
                {"datetime": r.datetime, "load_mw": r.load_mw}
                for r in load_records
            ])

            # Query Weather data
            weather_query = session.query(WeatherData)
            if start_date:
                weather_query = weather_query.filter(WeatherData.datetime >= start_date)
            if end_date:
                weather_query = weather_query.filter(WeatherData.datetime <= end_date)

            weather_records = weather_query.order_by(WeatherData.datetime).all()
            weather_df = pd.DataFrame([{
                "datetime": r.datetime,
                "temp": r.temp,
                "feelslike": r.feelslike,
                "humidity": r.humidity,
                "dew": r.dew,
                "windspeed": r.windspeed,
                "cloudcover": r.cloudcover,
                "pressure": r.pressure,
                "visibility": r.visibility,
                "solarradiation": r.solarradiation,
                "conditions": r.conditions
            } for r in weather_records])

        logger.info(f"Loaded {len(load_df)} load records and {len(weather_df)} weather records")
        return load_df, weather_df

    def load_holidays(self) -> List[datetime]:
        """Load holiday dates from database."""
        if self._holidays is not None:
            return self._holidays

        with session_scope() as session:
            holidays = session.query(Holiday).all()
            self._holidays = [h.date for h in holidays]

        logger.info(f"Loaded {len(self._holidays)} holiday dates")
        return self._holidays

    def detect_outliers_zscore(
        self,
        df: pd.DataFrame,
        column: str,
        threshold: float = 3.0
    ) -> pd.Series:
        """
        Detect outliers using Z-score method.

        Args:
            df: DataFrame
            column: Column to check
            threshold: Z-score threshold (default 3.0)

        Returns:
            Boolean series where True indicates outlier
        """
        mean = df[column].mean()
        std = df[column].std()
        z_scores = np.abs((df[column] - mean) / std)
        return z_scores > threshold

    def detect_outliers_iqr(
        self,
        df: pd.DataFrame,
        column: str,
        k: float = 1.5
    ) -> pd.Series:
        """
        Detect outliers using IQR method.

        Args:
            df: DataFrame
            column: Column to check
            k: IQR multiplier (default 1.5)

        Returns:
            Boolean series where True indicates outlier
        """
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - k * IQR
        upper_bound = Q3 + k * IQR
        return (df[column] < lower_bound) | (df[column] > upper_bound)

    def handle_load_outliers(
        self,
        df: pd.DataFrame,
        method: str = "zscore",
        threshold: float = 3.0,
        action: str = "remove"
    ) -> pd.DataFrame:
        """
        Handle outliers in Load data.

        Args:
            df: Load DataFrame
            method: Detection method ("zscore" or "iqr")
            threshold: Threshold for detection
            action: How to handle ("remove" or "cap")

        Returns:
            DataFrame with outliers handled
        """
        df = df.copy()

        if method == "zscore":
            outliers = self.detect_outliers_zscore(df, "load_mw", threshold)
        else:
            outliers = self.detect_outliers_iqr(df, "load_mw", threshold)

        outlier_count = outliers.sum()
        logger.info(f"Detected {outlier_count} outliers in Load data ({outlier_count/len(df)*100:.2f}%)")

        if action == "remove":
            df = df[~outliers].reset_index(drop=True)
        elif action == "cap":
            Q1 = df["load_mw"].quantile(0.25)
            Q3 = df["load_mw"].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            df.loc[df["load_mw"] < lower, "load_mw"] = lower
            df.loc[df["load_mw"] > upper, "load_mw"] = upper

        return df

    def handle_weather_missing(
        self,
        df: pd.DataFrame,
        method: str = "interpolate"
    ) -> pd.DataFrame:
        """
        Handle missing values in Weather data.

        Args:
            df: Weather DataFrame
            method: Imputation method ("interpolate", "ffill", "mean")

        Returns:
            DataFrame with missing values handled
        """
        df = df.copy()

        # Count missing values
        missing_counts = df.isnull().sum()
        total_missing = missing_counts.sum()
        logger.info(f"Weather data missing values: {total_missing} total")

        for col in self.WEATHER_FEATURES:
            if col not in df.columns:
                continue

            missing = df[col].isnull().sum()
            if missing > 0:
                logger.debug(f"  {col}: {missing} missing ({missing/len(df)*100:.2f}%)")

                if method == "interpolate":
                    df[col] = df[col].interpolate(method="linear", limit_direction="both")
                elif method == "ffill":
                    df[col] = df[col].fillna(method="ffill").fillna(method="bfill")
                elif method == "mean":
                    df[col] = df[col].fillna(df[col].mean())

        return df

    def merge_load_weather(
        self,
        load_df: pd.DataFrame,
        weather_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Merge Load and Weather data by datetime.

        Args:
            load_df: Load DataFrame with datetime and load_mw
            weather_df: Weather DataFrame with datetime and weather features

        Returns:
            Merged DataFrame
        """
        # Ensure datetime columns are the same type
        load_df = load_df.copy()
        weather_df = weather_df.copy()

        load_df["datetime"] = pd.to_datetime(load_df["datetime"])
        weather_df["datetime"] = pd.to_datetime(weather_df["datetime"])

        # Merge on datetime
        merged = pd.merge(load_df, weather_df, on="datetime", how="inner")

        logger.info(f"Merged data: {len(merged)} records (from {len(load_df)} load, {len(weather_df)} weather)")

        return merged

    def add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add calendar features to DataFrame.

        Features added:
        - hour: Hour of day (0-23)
        - day_of_week: Day of week (0=Monday, 6=Sunday)
        - month: Month (1-12)
        - is_weekend: 1 if Saturday/Sunday, 0 otherwise
        - day_of_year: Day of year (1-366)

        Args:
            df: DataFrame with datetime column

        Returns:
            DataFrame with calendar features added
        """
        df = df.copy()
        dt = pd.to_datetime(df["datetime"])

        df["hour"] = dt.dt.hour
        df["day_of_week"] = dt.dt.dayofweek
        df["month"] = dt.dt.month
        df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
        df["day_of_year"] = dt.dt.dayofyear

        logger.info("Added calendar features: hour, day_of_week, month, is_weekend, day_of_year")

        return df

    def exclude_holidays(
        self,
        df: pd.DataFrame,
        holidays: Optional[List[datetime]] = None
    ) -> pd.DataFrame:
        """
        Exclude holiday dates from DataFrame.

        Args:
            df: DataFrame with datetime column
            holidays: List of holiday dates (if None, loads from DB)

        Returns:
            DataFrame with holidays excluded
        """
        if holidays is None:
            holidays = self.load_holidays()

        df = df.copy()
        dt = pd.to_datetime(df["datetime"])

        # Create set of holiday dates (date only, no time)
        holiday_dates = set(h.date() if hasattr(h, 'date') else h for h in holidays)

        # Filter out holidays
        is_holiday = dt.dt.date.isin(holiday_dates)
        excluded_count = is_holiday.sum()

        df = df[~is_holiday].reset_index(drop=True)

        logger.info(f"Excluded {excluded_count} records on {len(holiday_dates)} holiday dates")

        return df

    def prepare_features(
        self,
        df: pd.DataFrame,
        fit_scaler: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features and target for model training/inference.

        Args:
            df: Preprocessed DataFrame with all features
            fit_scaler: Whether to fit new scalers (True for training)

        Returns:
            Tuple of (features, target, feature_names)
        """
        # Define feature columns
        feature_cols = []

        # Weather features
        for col in self.WEATHER_FEATURES:
            if col in df.columns:
                feature_cols.append(col)

        # Calendar features
        for col in self.CALENDAR_FEATURES:
            if col in df.columns:
                feature_cols.append(col)

        self.feature_columns = feature_cols

        # Extract features and target
        X = df[feature_cols].values.astype(np.float32)
        y = df["load_mw"].values.astype(np.float32)

        # Scale features
        if fit_scaler:
            if self.scaler_type == "standard":
                self.feature_scaler = StandardScaler()
                self.target_scaler = StandardScaler()
            else:
                self.feature_scaler = MinMaxScaler()
                self.target_scaler = MinMaxScaler()

            X = self.feature_scaler.fit_transform(X)
            y = self.target_scaler.fit_transform(y.reshape(-1, 1)).flatten()
        else:
            if self.feature_scaler is None:
                raise ValueError("Scalers not fitted. Call with fit_scaler=True first.")
            X = self.feature_scaler.transform(X)
            y = self.target_scaler.transform(y.reshape(-1, 1)).flatten()

        logger.info(f"Prepared {len(feature_cols)} features: {feature_cols}")

        return X, y, feature_cols

    def create_sequences(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sequence_length: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM/RNN training.

        Args:
            X: Feature array (n_samples, n_features)
            y: Target array (n_samples,)
            sequence_length: Number of time steps to look back

        Returns:
            Tuple of (X_seq, y_seq) where:
            - X_seq: (n_samples - sequence_length, sequence_length, n_features)
            - y_seq: (n_samples - sequence_length,)
        """
        X_seq, y_seq = [], []

        for i in range(sequence_length, len(X)):
            X_seq.append(X[i - sequence_length:i])
            y_seq.append(y[i])

        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)

        logger.info(f"Created sequences: X={X_seq.shape}, y={y_seq.shape}")

        return X_seq, y_seq

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled target values.

        Args:
            y_scaled: Scaled target values

        Returns:
            Original scale target values
        """
        if self.target_scaler is None:
            raise ValueError("Target scaler not fitted")

        return self.target_scaler.inverse_transform(
            y_scaled.reshape(-1, 1)
        ).flatten()

    def save_scalers(self, path: str):
        """
        Save fitted scalers to file.

        Args:
            path: Path to save scalers (without extension)
        """
        data = {
            "feature_scaler": self.feature_scaler,
            "target_scaler": self.target_scaler,
            "feature_columns": self.feature_columns,
            "scaler_type": self.scaler_type
        }

        with open(f"{path}_scalers.pkl", "wb") as f:
            pickle.dump(data, f)

        logger.info(f"Saved scalers to {path}_scalers.pkl")

    def load_scalers(self, path: str):
        """
        Load scalers from file.

        Args:
            path: Path to load scalers from (without extension)
        """
        with open(f"{path}_scalers.pkl", "rb") as f:
            data = pickle.load(f)

        self.feature_scaler = data["feature_scaler"]
        self.target_scaler = data["target_scaler"]
        self.feature_columns = data["feature_columns"]
        self.scaler_type = data["scaler_type"]

        logger.info(f"Loaded scalers from {path}_scalers.pkl")

    def preprocess_for_training(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        exclude_holidays: bool = True,
        sequence_length: int = 24,
        outlier_method: str = "zscore",
        outlier_threshold: float = 3.0
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Full preprocessing pipeline for training.

        Args:
            start_date: Training start date
            end_date: Training end date
            exclude_holidays: Whether to exclude holidays
            sequence_length: Sequence length for LSTM
            outlier_method: Method for outlier detection
            outlier_threshold: Threshold for outlier detection

        Returns:
            Tuple of (X_sequences, y_sequences, processed_df)
        """
        logger.info("Starting preprocessing pipeline for training")

        # Load data
        load_df, weather_df = self.load_data_from_db(start_date, end_date)

        if load_df.empty or weather_df.empty:
            raise ValueError("No data available for the specified date range")

        # Handle outliers in load
        load_df = self.handle_load_outliers(
            load_df, method=outlier_method, threshold=outlier_threshold
        )

        # Handle missing values in weather
        weather_df = self.handle_weather_missing(weather_df)

        # Merge data
        merged_df = self.merge_load_weather(load_df, weather_df)

        # Add calendar features
        merged_df = self.add_calendar_features(merged_df)

        # Exclude holidays if requested
        if exclude_holidays:
            merged_df = self.exclude_holidays(merged_df)

        # Sort by datetime
        merged_df = merged_df.sort_values("datetime").reset_index(drop=True)

        # Prepare features (fit scalers)
        X, y, feature_names = self.prepare_features(merged_df, fit_scaler=True)

        # Create sequences
        X_seq, y_seq = self.create_sequences(X, y, sequence_length)

        logger.info(f"Preprocessing complete: {X_seq.shape[0]} sequences")

        return X_seq, y_seq, merged_df

    def preprocess_for_inference(
        self,
        start_date: datetime,
        end_date: datetime,
        sequence_length: int = 24
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Preprocessing for inference (prediction).

        Args:
            start_date: Start date for features
            end_date: End date for prediction
            sequence_length: Sequence length for LSTM

        Returns:
            Tuple of (X_sequences, dates_df)
        """
        logger.info(f"Preprocessing for inference: {start_date} to {end_date}")

        # Load data (include extra days for sequence)
        extended_start = start_date - timedelta(hours=sequence_length)
        load_df, weather_df = self.load_data_from_db(extended_start, end_date)

        # Handle missing values
        weather_df = self.handle_weather_missing(weather_df)

        # Merge
        merged_df = self.merge_load_weather(load_df, weather_df)

        # Add calendar features
        merged_df = self.add_calendar_features(merged_df)

        # Sort by datetime
        merged_df = merged_df.sort_values("datetime").reset_index(drop=True)

        # Prepare features (use existing scalers)
        X, _, _ = self.prepare_features(merged_df, fit_scaler=False)

        # Create sequences
        X_seq, _ = self.create_sequences(X, np.zeros(len(X)), sequence_length)

        # Get corresponding dates
        dates_df = merged_df.iloc[sequence_length:][["datetime"]].reset_index(drop=True)

        return X_seq, dates_df
