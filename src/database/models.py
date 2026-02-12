"""
Database Models for Load Forecasting Application

Tables:
- LoadData: Hourly electricity load data for NYC
- WeatherData: Hourly weather data
- Forecast: Model predictions
- Holiday: US holidays for training exclusion
"""

from datetime import datetime as dt
from sqlalchemy import (
    Column, Integer, Float, String, DateTime, Boolean,
    Index, UniqueConstraint, Text
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def utcnow():
    """Return current UTC time."""
    return dt.utcnow()


class LoadData(Base):
    """
    Hourly electricity load data.
    Filtered to NYC zone and resampled to full hours (HH:00:00).
    """
    __tablename__ = "load_data"

    id = Column(Integer, primary_key=True, autoincrement=True)
    datetime = Column(DateTime, nullable=False, index=True)
    zone = Column(String(50), nullable=False, default="N.Y.C.")
    load_mw = Column(Float, nullable=False)  # Load in MW

    # Metadata
    source_file = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=utcnow)

    __table_args__ = (
        UniqueConstraint("datetime", "zone", name="uq_load_datetime_zone"),
        Index("ix_load_datetime_zone", "datetime", "zone"),
    )

    def __repr__(self):
        return f"<LoadData(datetime={self.datetime}, zone={self.zone}, load_mw={self.load_mw})>"


class WeatherData(Base):
    """
    Hourly weather data.
    Contains temperature, humidity, wind speed, etc.
    """
    __tablename__ = "weather_data"

    id = Column(Integer, primary_key=True, autoincrement=True)
    datetime = Column(DateTime, nullable=False, index=True)
    location = Column(String(100), nullable=True)  # e.g., "New York City, NY"

    # Weather features
    temp = Column(Float, nullable=True)  # Temperature (F or C based on source)
    feelslike = Column(Float, nullable=True)  # Feels like temperature
    humidity = Column(Float, nullable=True)  # Relative humidity %
    dew = Column(Float, nullable=True)  # Dew point
    precip = Column(Float, nullable=True)  # Precipitation
    windspeed = Column(Float, nullable=True)  # Wind speed
    winddir = Column(Float, nullable=True)  # Wind direction (degrees)
    pressure = Column(Float, nullable=True)  # Atmospheric pressure
    cloudcover = Column(Float, nullable=True)  # Cloud cover %
    visibility = Column(Float, nullable=True)  # Visibility
    solarradiation = Column(Float, nullable=True)  # Solar radiation
    solarenergy = Column(Float, nullable=True)  # Solar energy
    uvindex = Column(Float, nullable=True)  # UV index
    conditions = Column(String(100), nullable=True)  # Weather conditions text

    # Metadata
    source_file = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=utcnow)

    __table_args__ = (
        UniqueConstraint("datetime", "location", name="uq_weather_datetime_location"),
        Index("ix_weather_datetime", "datetime"),
    )

    def __repr__(self):
        return f"<WeatherData(datetime={self.datetime}, temp={self.temp})>"


class Forecast(Base):
    """
    Model predictions for electricity load.
    Multiple forecasts can exist for the same target datetime;
    the most recent (by created_at) is considered current.
    """
    __tablename__ = "forecasts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    target_datetime = Column(DateTime, nullable=False, index=True)
    predicted_load_mw = Column(Float, nullable=False)

    # Optional: actual value for evaluation
    actual_load_mw = Column(Float, nullable=True)

    # Model metadata
    model_name = Column(String(100), nullable=True)
    model_version = Column(String(50), nullable=True)

    # Timestamps
    created_at = Column(DateTime, default=utcnow, index=True)

    __table_args__ = (
        Index("ix_forecast_target_created", "target_datetime", "created_at"),
    )

    def __repr__(self):
        return f"<Forecast(target={self.target_datetime}, predicted={self.predicted_load_mw})>"


class Holiday(Base):
    """
    US holidays for training data exclusion.
    Records from this table are used to filter out training data.
    """
    __tablename__ = "holidays"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(DateTime, nullable=False, unique=True, index=True)  # Date only (time = 00:00:00)
    name = Column(String(100), nullable=True)  # Holiday name

    # Metadata
    source_file = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=utcnow)

    def __repr__(self):
        return f"<Holiday(date={self.date}, name={self.name})>"


class TrainingRun(Base):
    """
    Log of training runs for experiment tracking.
    """
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # Training period
    train_start_date = Column(DateTime, nullable=False)
    train_end_date = Column(DateTime, nullable=False)

    # Hyperparameters (stored as JSON string for flexibility)
    hyperparameters = Column(Text, nullable=True)

    # Results
    final_train_loss = Column(Float, nullable=True)
    final_val_loss = Column(Float, nullable=True)
    best_val_loss = Column(Float, nullable=True)
    training_time_seconds = Column(Float, nullable=True)

    # Model file
    model_path = Column(String(500), nullable=True)

    # Status
    status = Column(String(50), default="running")  # running, completed, failed
    error_message = Column(Text, nullable=True)

    # Timestamps
    started_at = Column(DateTime, default=utcnow)
    completed_at = Column(DateTime, nullable=True)

    def __repr__(self):
        return f"<TrainingRun(id={self.id}, status={self.status})>"
