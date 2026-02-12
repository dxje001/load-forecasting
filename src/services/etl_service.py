"""
ETL Service for Load Forecasting Application

Handles import of:
- Load data (CSV): Filter NYC zone, resample to hourly
- Weather data (CSV): Parse with proper handling of commas in location name
- Holidays (XLSX): Parse US holidays for training exclusion

Author: Load Forecasting Team
"""

import os
import glob
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass

import pandas as pd
import numpy as np

from database import session_scope, LoadData, WeatherData, Holiday
from utils import get_logger

logger = get_logger("etl")


@dataclass
class ImportStats:
    """Statistics from data import operation."""
    load_records: int = 0
    weather_records: int = 0
    holiday_records: int = 0
    load_files_processed: int = 0
    weather_files_processed: int = 0
    errors: List[str] = None
    warnings: List[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []


class ETLService:
    """
    Extract-Transform-Load service for importing training data.

    Handles:
    - Load data: 5-min interval CSV files, filters to NYC and hourly
    - Weather data: Hourly CSV files with location containing comma
    - Holidays: XLSX file with US holidays
    """

    NYC_ZONE = "N.Y.C."
    LOAD_COLUMNS = ["Time Stamp", "Time Zone", "Name", "PTID", "Load"]
    WEATHER_REQUIRED_COLUMNS = ["datetime", "temp"]

    def __init__(self):
        self.stats = ImportStats()

    def find_data_folders(self, root_path: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Find Load, Weather and Holiday paths within root folder.

        Args:
            root_path: Root folder containing training data

        Returns:
            Tuple of (load_folder, weather_folder, holiday_file) paths
        """
        load_folder = None
        weather_folder = None
        holiday_file = None

        if not os.path.exists(root_path):
            logger.error(f"Root path does not exist: {root_path}")
            return None, None, None

        for item in os.listdir(root_path):
            item_path = os.path.join(root_path, item)

            if os.path.isdir(item_path):
                item_lower = item.lower()
                if "load" in item_lower:
                    load_folder = item_path
                    logger.info(f"Found Load folder: {item}")
                elif "weather" in item_lower:
                    weather_folder = item_path
                    logger.info(f"Found Weather folder: {item}")

            elif item.endswith('.xlsx'):
                # Prefer file with 'holiday' in name
                if "holiday" in item.lower():
                    holiday_file = item_path
                    logger.info(f"Found Holiday file: {item}")
                elif holiday_file is None:
                    holiday_file = item_path
                    logger.info(f"Using XLSX as Holiday file: {item}")

        return load_folder, weather_folder, holiday_file

    def parse_load_csv(self, file_path: str) -> pd.DataFrame:
        """
        Parse a single Load CSV file.

        Filters:
        - Only NYC zone (Name == 'N.Y.C.')
        - Only full hours (HH:00:00)

        Args:
            file_path: Path to CSV file

        Returns:
            DataFrame with datetime, zone, load_mw columns
        """
        try:
            df = pd.read_csv(file_path)

            # Validate columns
            if not all(col in df.columns for col in ["Time Stamp", "Name", "Load"]):
                logger.warning(f"Missing columns in {file_path}")
                return pd.DataFrame()

            # Filter to NYC only
            df = df[df["Name"] == self.NYC_ZONE].copy()

            if df.empty:
                return pd.DataFrame()

            # Parse datetime
            df["datetime"] = pd.to_datetime(df["Time Stamp"], format="%m/%d/%Y %H:%M:%S")

            # Filter to full hours only (minute == 0, second == 0)
            df = df[
                (df["datetime"].dt.minute == 0) &
                (df["datetime"].dt.second == 0)
            ].copy()

            if df.empty:
                return pd.DataFrame()

            # Select and rename columns
            result = pd.DataFrame({
                "datetime": df["datetime"],
                "zone": self.NYC_ZONE,
                "load_mw": df["Load"].astype(float),
                "source_file": os.path.basename(file_path)
            })

            return result

        except Exception as e:
            logger.error(f"Error parsing Load file {file_path}: {e}")
            self.stats.errors.append(f"Load file error: {file_path} - {str(e)}")
            return pd.DataFrame()

    def parse_weather_csv(self, file_path: str) -> pd.DataFrame:
        """
        Parse a Weather CSV file.

        Handles:
        - Location name with comma ("New York City, NY")
        - Missing values in various columns

        Args:
            file_path: Path to CSV file

        Returns:
            DataFrame with weather data
        """
        try:
            # Read CSV - pandas handles quoted fields with commas correctly
            df = pd.read_csv(file_path)

            # Validate required columns
            if "datetime" not in df.columns:
                logger.warning(f"Missing 'datetime' column in {file_path}")
                return pd.DataFrame()

            # Parse datetime
            df["datetime"] = pd.to_datetime(df["datetime"])

            # Get location from 'name' column if exists
            location = None
            if "name" in df.columns:
                location = df["name"].iloc[0] if len(df) > 0 else None

            # Select weather columns (handle missing columns gracefully)
            weather_columns = {
                "datetime": "datetime",
                "temp": "temp",
                "feelslike": "feelslike",
                "humidity": "humidity",
                "dew": "dew",
                "precip": "precip",
                "windspeed": "windspeed",
                "winddir": "winddir",
                "sealevelpressure": "pressure",
                "cloudcover": "cloudcover",
                "visibility": "visibility",
                "solarradiation": "solarradiation",
                "solarenergy": "solarenergy",
                "uvindex": "uvindex",
                "conditions": "conditions"
            }

            result = pd.DataFrame()
            result["datetime"] = df["datetime"]
            result["location"] = location
            result["source_file"] = os.path.basename(file_path)

            for src_col, dest_col in weather_columns.items():
                if src_col == "datetime":
                    continue
                if src_col in df.columns:
                    result[dest_col] = df[src_col]
                else:
                    result[dest_col] = None

            return result

        except Exception as e:
            logger.error(f"Error parsing Weather file {file_path}: {e}")
            self.stats.errors.append(f"Weather file error: {file_path} - {str(e)}")
            return pd.DataFrame()

    def parse_holidays_xlsx(self, file_path: str) -> pd.DataFrame:
        """
        Parse Holidays XLSX file.

        Expected structure:
        - Column with dates (usually 'Unnamed: 2' due to header issues)
        - Column with holiday names (usually 'Unnamed: 3')

        Args:
            file_path: Path to XLSX file

        Returns:
            DataFrame with date and name columns
        """
        try:
            df = pd.read_excel(file_path)

            # Find date column (datetime type)
            date_col = None
            name_col = None

            for col in df.columns:
                if df[col].dtype == 'datetime64[ns]' or 'datetime64' in str(df[col].dtype):
                    date_col = col
                elif df[col].dtype == 'object' or df[col].dtype == 'str':
                    # Check if this looks like holiday names (not day names)
                    sample = df[col].dropna().iloc[:5].tolist() if len(df[col].dropna()) >= 5 else df[col].dropna().tolist()
                    days_of_week = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                    if not any(s in days_of_week for s in sample):
                        name_col = col

            if date_col is None:
                logger.error(f"No date column found in {file_path}")
                return pd.DataFrame()

            result = pd.DataFrame()
            result["date"] = pd.to_datetime(df[date_col])

            if name_col:
                result["name"] = df[name_col]
            else:
                result["name"] = "Holiday"

            result["source_file"] = os.path.basename(file_path)

            # Remove rows with NaT dates
            result = result.dropna(subset=["date"])

            # Remove duplicate dates (keep first occurrence)
            dup_count = result["date"].duplicated().sum()
            if dup_count > 0:
                logger.warning(f"Removing {dup_count} duplicate holiday dates")
                result = result.drop_duplicates(subset=["date"], keep="first")

            logger.info(f"Parsed {len(result)} unique holidays from {file_path}")
            return result

        except Exception as e:
            logger.error(f"Error parsing Holiday file {file_path}: {e}")
            self.stats.errors.append(f"Holiday file error: {file_path} - {str(e)}")
            return pd.DataFrame()

    def import_load_data(self, load_folder: str, clear_existing: bool = True) -> int:
        """
        Import all Load data from folder structure.

        Expects structure: load_folder/YYYYMMDD_csv/YYYYMMDD.csv

        Args:
            load_folder: Root folder containing Load CSV subfolders
            clear_existing: Whether to clear existing Load data before import

        Returns:
            Number of records imported
        """
        logger.info(f"Starting Load data import from: {load_folder}")

        # Find all CSV files recursively
        csv_files = []
        for root, dirs, files in os.walk(load_folder):
            for file in files:
                if file.endswith('.csv'):
                    csv_files.append(os.path.join(root, file))

        logger.info(f"Found {len(csv_files)} Load CSV files")

        if not csv_files:
            self.stats.warnings.append("No Load CSV files found")
            return 0

        # Parse all files
        all_data = []
        for csv_file in csv_files:
            df = self.parse_load_csv(csv_file)
            if not df.empty:
                all_data.append(df)
                self.stats.load_files_processed += 1

        if not all_data:
            self.stats.warnings.append("No valid Load data parsed")
            return 0

        # Combine all data
        combined = pd.concat(all_data, ignore_index=True)

        # Remove rows with NaN load values
        nan_count = combined["load_mw"].isna().sum()
        if nan_count > 0:
            logger.warning(f"Removing {nan_count} rows with NaN load values")
            combined = combined.dropna(subset=["load_mw"])

        # Remove duplicates (same datetime)
        combined = combined.drop_duplicates(subset=["datetime"], keep="first")

        # Sort by datetime
        combined = combined.sort_values("datetime").reset_index(drop=True)

        logger.info(f"Total Load records to import: {len(combined)}")

        # Import to database
        with session_scope() as session:
            if clear_existing:
                deleted = session.query(LoadData).delete()
                session.commit()  # Commit delete before insert
                logger.info(f"Cleared {deleted} existing Load records")

            # Bulk insert
            records = []
            for _, row in combined.iterrows():
                load_val = float(row["load_mw"])
                record = LoadData(
                    datetime=row["datetime"].to_pydatetime(),
                    zone=row["zone"],
                    load_mw=load_val,
                    source_file=row["source_file"]
                )
                records.append(record)

            session.bulk_save_objects(records)
            self.stats.load_records = len(records)

        logger.info(f"Imported {self.stats.load_records} Load records")
        return self.stats.load_records

    def import_weather_data(self, weather_folder: str, clear_existing: bool = True) -> int:
        """
        Import all Weather data from folder structure.

        Expects structure: weather_folder/location_folder/weather_files.csv

        Args:
            weather_folder: Root folder containing Weather CSV files
            clear_existing: Whether to clear existing Weather data before import

        Returns:
            Number of records imported
        """
        logger.info(f"Starting Weather data import from: {weather_folder}")

        # Find all CSV files recursively
        csv_files = []
        for root, dirs, files in os.walk(weather_folder):
            for file in files:
                if file.endswith('.csv'):
                    csv_files.append(os.path.join(root, file))

        logger.info(f"Found {len(csv_files)} Weather CSV files")

        if not csv_files:
            self.stats.warnings.append("No Weather CSV files found")
            return 0

        # Parse all files
        all_data = []
        for csv_file in csv_files:
            df = self.parse_weather_csv(csv_file)
            if not df.empty:
                all_data.append(df)
                self.stats.weather_files_processed += 1

        if not all_data:
            self.stats.warnings.append("No valid Weather data parsed")
            return 0

        # Combine all data
        combined = pd.concat(all_data, ignore_index=True)

        # Remove duplicates (same datetime + location)
        combined = combined.drop_duplicates(subset=["datetime", "location"], keep="first")

        # Sort by datetime
        combined = combined.sort_values("datetime").reset_index(drop=True)

        logger.info(f"Total Weather records to import: {len(combined)}")

        # Import to database
        with session_scope() as session:
            if clear_existing:
                deleted = session.query(WeatherData).delete()
                session.commit()  # Commit delete before insert
                logger.info(f"Cleared {deleted} existing Weather records")

            # Bulk insert
            records = []
            for _, row in combined.iterrows():
                record = WeatherData(
                    datetime=row["datetime"].to_pydatetime(),
                    location=row.get("location"),
                    temp=row.get("temp") if pd.notna(row.get("temp")) else None,
                    feelslike=row.get("feelslike") if pd.notna(row.get("feelslike")) else None,
                    humidity=row.get("humidity") if pd.notna(row.get("humidity")) else None,
                    dew=row.get("dew") if pd.notna(row.get("dew")) else None,
                    precip=row.get("precip") if pd.notna(row.get("precip")) else None,
                    windspeed=row.get("windspeed") if pd.notna(row.get("windspeed")) else None,
                    winddir=row.get("winddir") if pd.notna(row.get("winddir")) else None,
                    pressure=row.get("pressure") if pd.notna(row.get("pressure")) else None,
                    cloudcover=row.get("cloudcover") if pd.notna(row.get("cloudcover")) else None,
                    visibility=row.get("visibility") if pd.notna(row.get("visibility")) else None,
                    solarradiation=row.get("solarradiation") if pd.notna(row.get("solarradiation")) else None,
                    solarenergy=row.get("solarenergy") if pd.notna(row.get("solarenergy")) else None,
                    uvindex=row.get("uvindex") if pd.notna(row.get("uvindex")) else None,
                    conditions=row.get("conditions") if pd.notna(row.get("conditions")) else None,
                    source_file=row.get("source_file")
                )
                records.append(record)

            session.bulk_save_objects(records)
            self.stats.weather_records = len(records)

        logger.info(f"Imported {self.stats.weather_records} Weather records")
        return self.stats.weather_records

    def import_holidays(self, holiday_file: str, clear_existing: bool = True) -> int:
        """
        Import Holidays from XLSX file.

        Args:
            holiday_file: Path to XLSX file
            clear_existing: Whether to clear existing Holiday data before import

        Returns:
            Number of records imported
        """
        logger.info(f"Starting Holiday import from: {holiday_file}")

        df = self.parse_holidays_xlsx(holiday_file)

        if df.empty:
            self.stats.warnings.append("No valid Holiday data parsed")
            return 0

        # Import to database
        with session_scope() as session:
            if clear_existing:
                deleted = session.query(Holiday).delete()
                session.commit()  # Commit delete before insert
                logger.info(f"Cleared {deleted} existing Holiday records")

            # Bulk insert
            records = []
            for _, row in df.iterrows():
                # Normalize to date only (midnight)
                date_val = row["date"]
                if hasattr(date_val, 'to_pydatetime'):
                    date_val = date_val.to_pydatetime()
                date_val = datetime(date_val.year, date_val.month, date_val.day)

                record = Holiday(
                    date=date_val,
                    name=row.get("name"),
                    source_file=row.get("source_file")
                )
                records.append(record)

            session.bulk_save_objects(records)
            self.stats.holiday_records = len(records)

        logger.info(f"Imported {self.stats.holiday_records} Holiday records")
        return self.stats.holiday_records

    def run_full_import(self, root_path: str, clear_existing: bool = True) -> ImportStats:
        """
        Run full import of all data types.

        Args:
            root_path: Root folder containing training data
            clear_existing: Whether to clear existing data before import

        Returns:
            ImportStats with results
        """
        self.stats = ImportStats()

        logger.info(f"Starting full import from: {root_path}")

        # Find data folders
        load_folder, weather_folder, holiday_file = self.find_data_folders(root_path)

        # Import Load data
        if load_folder:
            try:
                self.import_load_data(load_folder, clear_existing)
            except Exception as e:
                logger.error(f"Load import failed: {e}")
                self.stats.errors.append(f"Load import failed: {str(e)}")
        else:
            self.stats.warnings.append("Load folder not found")

        # Import Weather data
        if weather_folder:
            try:
                self.import_weather_data(weather_folder, clear_existing)
            except Exception as e:
                logger.error(f"Weather import failed: {e}")
                self.stats.errors.append(f"Weather import failed: {str(e)}")
        else:
            self.stats.warnings.append("Weather folder not found")

        # Import Holidays
        if holiday_file:
            try:
                self.import_holidays(holiday_file, clear_existing)
            except Exception as e:
                logger.error(f"Holiday import failed: {e}")
                self.stats.errors.append(f"Holiday import failed: {str(e)}")
        else:
            self.stats.warnings.append("Holiday file not found")

        logger.info(f"Import complete. Load: {self.stats.load_records}, Weather: {self.stats.weather_records}, Holidays: {self.stats.holiday_records}")

        return self.stats


def run_import(root_path: str) -> ImportStats:
    """
    Convenience function to run full import.

    Args:
        root_path: Root folder containing training data

    Returns:
        ImportStats with results
    """
    service = ETLService()
    return service.run_full_import(root_path)


def run_import_from_files(
    load_files: List = None,
    weather_files: List = None,
    holiday_file = None
) -> ImportStats:
    """
    Import data from uploaded files (Streamlit file_uploader).

    Args:
        load_files: List of uploaded Load CSV files
        weather_files: List of uploaded Weather CSV files
        holiday_file: Uploaded Holiday Excel file

    Returns:
        ImportStats with results
    """
    service = ETLService()
    service.stats = ImportStats()

    logger.info("Starting import from uploaded files")

    # Import Load data from uploaded files
    if load_files:
        try:
            all_load_data = []
            for uploaded_file in load_files:
                try:
                    df = pd.read_csv(uploaded_file)

                    # Validate columns
                    if not all(col in df.columns for col in ["Time Stamp", "Name", "Load"]):
                        logger.warning(f"Missing columns in {uploaded_file.name}")
                        service.stats.warnings.append(f"Missing columns in {uploaded_file.name}")
                        continue

                    # Filter to NYC only
                    df = df[df["Name"] == service.NYC_ZONE].copy()

                    if df.empty:
                        continue

                    # Parse datetime
                    df["datetime"] = pd.to_datetime(df["Time Stamp"], format="%m/%d/%Y %H:%M:%S")

                    # Filter to full hours only
                    df = df[
                        (df["datetime"].dt.minute == 0) &
                        (df["datetime"].dt.second == 0)
                    ].copy()

                    if df.empty:
                        continue

                    result = pd.DataFrame({
                        "datetime": df["datetime"],
                        "zone": service.NYC_ZONE,
                        "load_mw": df["Load"].astype(float),
                        "source_file": uploaded_file.name
                    })

                    all_load_data.append(result)
                    service.stats.load_files_processed += 1

                except Exception as e:
                    logger.error(f"Error parsing Load file {uploaded_file.name}: {e}")
                    service.stats.errors.append(f"Load file error: {uploaded_file.name} - {str(e)}")

            if all_load_data:
                combined = pd.concat(all_load_data, ignore_index=True)
                combined = combined.dropna(subset=["load_mw"])
                combined = combined.drop_duplicates(subset=["datetime"], keep="first")
                combined = combined.sort_values("datetime").reset_index(drop=True)

                with session_scope() as session:
                    deleted = session.query(LoadData).delete()
                    session.commit()
                    logger.info(f"Cleared {deleted} existing Load records")

                    records = []
                    for _, row in combined.iterrows():
                        record = LoadData(
                            datetime=row["datetime"].to_pydatetime(),
                            zone=row["zone"],
                            load_mw=float(row["load_mw"]),
                            source_file=row["source_file"]
                        )
                        records.append(record)

                    session.bulk_save_objects(records)
                    service.stats.load_records = len(records)

                logger.info(f"Imported {service.stats.load_records} Load records from uploaded files")

        except Exception as e:
            logger.error(f"Load import failed: {e}")
            service.stats.errors.append(f"Load import failed: {str(e)}")

    # Import Weather data from uploaded files
    if weather_files:
        try:
            all_weather_data = []
            for uploaded_file in weather_files:
                try:
                    df = pd.read_csv(uploaded_file)

                    if "datetime" not in df.columns:
                        logger.warning(f"Missing 'datetime' column in {uploaded_file.name}")
                        service.stats.warnings.append(f"Missing 'datetime' in {uploaded_file.name}")
                        continue

                    df["datetime"] = pd.to_datetime(df["datetime"])

                    location = None
                    if "name" in df.columns:
                        location = df["name"].iloc[0] if len(df) > 0 else None

                    weather_columns = {
                        "temp": "temp",
                        "feelslike": "feelslike",
                        "humidity": "humidity",
                        "dew": "dew",
                        "precip": "precip",
                        "windspeed": "windspeed",
                        "winddir": "winddir",
                        "sealevelpressure": "pressure",
                        "cloudcover": "cloudcover",
                        "visibility": "visibility",
                        "solarradiation": "solarradiation",
                        "solarenergy": "solarenergy",
                        "uvindex": "uvindex",
                        "conditions": "conditions"
                    }

                    result = pd.DataFrame()
                    result["datetime"] = df["datetime"]
                    result["location"] = location
                    result["source_file"] = uploaded_file.name

                    for src_col, dest_col in weather_columns.items():
                        if src_col in df.columns:
                            result[dest_col] = df[src_col]
                        else:
                            result[dest_col] = None

                    all_weather_data.append(result)
                    service.stats.weather_files_processed += 1

                except Exception as e:
                    logger.error(f"Error parsing Weather file {uploaded_file.name}: {e}")
                    service.stats.errors.append(f"Weather file error: {uploaded_file.name} - {str(e)}")

            if all_weather_data:
                combined = pd.concat(all_weather_data, ignore_index=True)
                combined = combined.drop_duplicates(subset=["datetime", "location"], keep="first")
                combined = combined.sort_values("datetime").reset_index(drop=True)

                with session_scope() as session:
                    deleted = session.query(WeatherData).delete()
                    session.commit()
                    logger.info(f"Cleared {deleted} existing Weather records")

                    records = []
                    for _, row in combined.iterrows():
                        record = WeatherData(
                            datetime=row["datetime"].to_pydatetime(),
                            location=row.get("location"),
                            temp=row.get("temp") if pd.notna(row.get("temp")) else None,
                            feelslike=row.get("feelslike") if pd.notna(row.get("feelslike")) else None,
                            humidity=row.get("humidity") if pd.notna(row.get("humidity")) else None,
                            dew=row.get("dew") if pd.notna(row.get("dew")) else None,
                            precip=row.get("precip") if pd.notna(row.get("precip")) else None,
                            windspeed=row.get("windspeed") if pd.notna(row.get("windspeed")) else None,
                            winddir=row.get("winddir") if pd.notna(row.get("winddir")) else None,
                            pressure=row.get("pressure") if pd.notna(row.get("pressure")) else None,
                            cloudcover=row.get("cloudcover") if pd.notna(row.get("cloudcover")) else None,
                            visibility=row.get("visibility") if pd.notna(row.get("visibility")) else None,
                            solarradiation=row.get("solarradiation") if pd.notna(row.get("solarradiation")) else None,
                            solarenergy=row.get("solarenergy") if pd.notna(row.get("solarenergy")) else None,
                            uvindex=row.get("uvindex") if pd.notna(row.get("uvindex")) else None,
                            conditions=row.get("conditions") if pd.notna(row.get("conditions")) else None,
                            source_file=row.get("source_file")
                        )
                        records.append(record)

                    session.bulk_save_objects(records)
                    service.stats.weather_records = len(records)

                logger.info(f"Imported {service.stats.weather_records} Weather records from uploaded files")

        except Exception as e:
            logger.error(f"Weather import failed: {e}")
            service.stats.errors.append(f"Weather import failed: {str(e)}")

    # Import Holidays from uploaded file
    if holiday_file:
        try:
            df = pd.read_excel(holiday_file)

            date_col = None
            name_col = None

            for col in df.columns:
                if df[col].dtype == 'datetime64[ns]' or 'datetime64' in str(df[col].dtype):
                    date_col = col
                elif df[col].dtype == 'object' or df[col].dtype == 'str':
                    sample = df[col].dropna().iloc[:5].tolist() if len(df[col].dropna()) >= 5 else df[col].dropna().tolist()
                    days_of_week = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                    if not any(s in days_of_week for s in sample):
                        name_col = col

            if date_col is None:
                service.stats.errors.append(f"No date column found in {holiday_file.name}")
            else:
                result = pd.DataFrame()
                result["date"] = pd.to_datetime(df[date_col])

                if name_col:
                    result["name"] = df[name_col]
                else:
                    result["name"] = "Holiday"

                result["source_file"] = holiday_file.name
                result = result.dropna(subset=["date"])
                result = result.drop_duplicates(subset=["date"], keep="first")

                with session_scope() as session:
                    deleted = session.query(Holiday).delete()
                    session.commit()
                    logger.info(f"Cleared {deleted} existing Holiday records")

                    records = []
                    for _, row in result.iterrows():
                        date_val = row["date"]
                        if hasattr(date_val, 'to_pydatetime'):
                            date_val = date_val.to_pydatetime()
                        date_val = datetime(date_val.year, date_val.month, date_val.day)

                        record = Holiday(
                            date=date_val,
                            name=row.get("name"),
                            source_file=row.get("source_file")
                        )
                        records.append(record)

                    session.bulk_save_objects(records)
                    service.stats.holiday_records = len(records)

                logger.info(f"Imported {service.stats.holiday_records} Holiday records from uploaded file")

        except Exception as e:
            logger.error(f"Holiday import failed: {e}")
            service.stats.errors.append(f"Holiday import failed: {str(e)}")

    logger.info(f"Import from files complete. Load: {service.stats.load_records}, Weather: {service.stats.weather_records}, Holidays: {service.stats.holiday_records}")

    return service.stats
