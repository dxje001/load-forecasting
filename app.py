"""
Load Forecasting Application - Main Entry Point

Streamlit-based UI for electricity load forecasting using neural networks.
Multi-layer architecture: UI -> Services -> Data Access -> Database

Author: Load Forecasting Team
"""

import streamlit as st
import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from database import init_database, get_db_manager
from utils import setup_logging, get_logger

# Initialize logging
setup_logging()
logger = get_logger("app")


def init_session_state():
    """Initialize Streamlit session state variables."""
    if "db_initialized" not in st.session_state:
        st.session_state.db_initialized = False
    if "import_status" not in st.session_state:
        st.session_state.import_status = None
    if "training_status" not in st.session_state:
        st.session_state.training_status = None
    if "model_loaded" not in st.session_state:
        st.session_state.model_loaded = False


def initialize_database():
    """Initialize database on first run."""
    if not st.session_state.db_initialized:
        try:
            init_database()
            st.session_state.db_initialized = True
            logger.info("Database initialized successfully")
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            st.error(f"Greška pri inicijalizaciji baze: {e}")


def render_import_tab():
    """Render the data import tab."""
    st.header("📥 Uvoz Podataka")
    st.markdown("""
    Uvezite CSV fajlove sa podacima o potrošnji električne energije (Load)
    i vremenskim prilikama (Weather), kao i listu praznika.
    """)

    # Import method selection
    import_method = st.radio(
        "Izaberite metod uvoza:",
        ["📁 Iz foldera (putanja)", "📤 Upload fajlova"],
        horizontal=True
    )

    if import_method == "📁 Iz foldera (putanja)":
        # Folder selection method
        st.subheader("Izbor Foldera sa Podacima")

        default_path = os.path.join(
            os.path.dirname(__file__),
            "Training Data", "Training Data"
        )

        data_folder = st.text_input(
            "Putanja do root foldera sa training podacima:",
            value=default_path if os.path.exists(default_path) else "",
            help="Folder treba da sadrži podfoldere 'NYS Load Data' i 'NYS Weather Data', te Excel fajl sa praznicima"
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔍 Proveri Strukturu", use_container_width=True):
                if data_folder and os.path.exists(data_folder) and os.path.isdir(data_folder):
                    st.write("**Pronađeni fajlovi:**")

                    # Check subfolders
                    load_folder = None
                    weather_folder = None
                    holiday_file = None

                    for item in os.listdir(data_folder):
                        item_path = os.path.join(data_folder, item)
                        if os.path.isdir(item_path):
                            if "load" in item.lower():
                                load_folder = item_path
                                csv_count = len([f for f in os.listdir(item_path) if f.endswith('.csv')])
                                st.success(f"✓ Load folder: {item} ({csv_count} CSV fajlova)")
                            elif "weather" in item.lower():
                                weather_folder = item_path
                                csv_count = len([f for f in os.listdir(item_path) if f.endswith('.csv')])
                                st.success(f"✓ Weather folder: {item} ({csv_count} CSV fajlova)")
                        elif item.endswith('.xlsx'):
                            if "holiday" in item.lower():
                                holiday_file = item_path
                                st.success(f"✓ Holiday fajl: {item}")

                    if not load_folder:
                        st.warning("⚠ Nije pronađen folder sa Load podacima")
                    if not weather_folder:
                        st.warning("⚠ Nije pronađen folder sa Weather podacima")
                    if not holiday_file:
                        st.warning("⚠ Nije pronađen Holiday Excel fajl")
                elif data_folder and os.path.exists(data_folder):
                    st.error("Izabrana putanja nije folder!")
                else:
                    st.error("Folder ne postoji!")

        with col2:
            if st.button("▶️ Pokreni Uvoz", type="primary", use_container_width=True, key="import_folder"):
                if data_folder and os.path.exists(data_folder) and os.path.isdir(data_folder):
                    from services import run_import

                    progress_container = st.empty()
                    progress_container.info("⏳ Uvoz podataka u toku... Molimo sačekajte.")

                    try:
                        stats = run_import(data_folder)

                        progress_container.empty()

                        if stats.errors:
                            st.warning(f"Uvoz završen sa {len(stats.errors)} greškama")
                            with st.expander("Prikaži greške"):
                                for err in stats.errors:
                                    st.error(err[:500])
                        else:
                            st.success("✅ Uvoz uspješno završen!")

                        st.write("**Rezultati uvoza:**")
                        col_a, col_b, col_c = st.columns(3)
                        col_a.metric("Load zapisa", f"{stats.load_records:,}")
                        col_b.metric("Weather zapisa", f"{stats.weather_records:,}")
                        col_c.metric("Praznika", stats.holiday_records)

                        if stats.warnings:
                            with st.expander("Upozorenja"):
                                for w in stats.warnings:
                                    st.warning(w)

                        st.session_state.import_status = "completed"

                    except Exception as e:
                        progress_container.empty()
                        st.error(f"Greška pri uvozu: {e}")
                        logger.error(f"Import failed: {e}")
                else:
                    st.error("Molimo izaberite validan folder!")

    else:
        # File upload method
        st.subheader("Upload Fajlova")

        # Load data files
        st.markdown("**1. Load podaci (CSV fajlovi)**")
        load_files = st.file_uploader(
            "Izaberite CSV fajlove sa Load podacima:",
            type=["csv"],
            accept_multiple_files=True,
            key="load_uploader",
            help="CSV fajlovi sa kolonama: timestamp, zone (N.Y.C.), load"
        )
        if load_files:
            st.success(f"✓ Izabrano {len(load_files)} Load fajlova")

        # Weather data files
        st.markdown("**2. Weather podaci (CSV fajlovi)**")
        weather_files = st.file_uploader(
            "Izaberite CSV fajlove sa Weather podacima:",
            type=["csv"],
            accept_multiple_files=True,
            key="weather_uploader",
            help="CSV fajlovi sa vremenskim podacima (temperatura, vlažnost, itd.)"
        )
        if weather_files:
            st.success(f"✓ Izabrano {len(weather_files)} Weather fajlova")

        # Holiday file
        st.markdown("**3. Praznici (Excel fajl)**")
        holiday_file = st.file_uploader(
            "Izaberite Excel fajl sa praznicima:",
            type=None,  # Accept all file types, validate by extension
            accept_multiple_files=False,
            key="holiday_uploader",
            help="Excel fajl (.xlsx ili .xls) sa kolonama: date, holiday"
        )
        if holiday_file:
            if holiday_file.name.endswith(('.xlsx', '.xls')):
                st.success(f"✓ Holiday fajl: {holiday_file.name}")
            else:
                st.warning(f"⚠ Fajl '{holiday_file.name}' nije Excel format (.xlsx/.xls)")

        st.divider()

        # Import button for uploaded files
        if st.button("▶️ Pokreni Uvoz", type="primary", use_container_width=True, key="import_upload"):
            if not load_files and not weather_files and not holiday_file:
                st.error("Molimo izaberite bar neke fajlove za uvoz!")
            else:
                from services import run_import_from_files

                # Validate holiday file extension
                valid_holiday_file = None
                if holiday_file and holiday_file.name.endswith(('.xlsx', '.xls')):
                    valid_holiday_file = holiday_file
                elif holiday_file:
                    st.warning(f"Holiday fajl '{holiday_file.name}' preskočen - nije Excel format")

                progress_container = st.empty()
                progress_container.info("⏳ Uvoz podataka u toku... Molimo sačekajte.")

                try:
                    stats = run_import_from_files(
                        load_files=load_files or [],
                        weather_files=weather_files or [],
                        holiday_file=valid_holiday_file
                    )

                    progress_container.empty()

                    if stats.errors:
                        st.warning(f"Uvoz završen sa {len(stats.errors)} greškama")
                        with st.expander("Prikaži greške"):
                            for err in stats.errors:
                                st.error(err[:500])
                    else:
                        st.success("✅ Uvoz uspješno završen!")

                    st.write("**Rezultati uvoza:**")
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Load zapisa", f"{stats.load_records:,}")
                    col_b.metric("Weather zapisa", f"{stats.weather_records:,}")
                    col_c.metric("Praznika", stats.holiday_records)

                    if stats.warnings:
                        with st.expander("Upozorenja"):
                            for w in stats.warnings:
                                st.warning(w)

                    st.session_state.import_status = "completed"

                except Exception as e:
                    progress_container.empty()
                    st.error(f"Greška pri uvozu: {e}")
                    logger.error(f"Import from files failed: {e}")

    # Import status
    st.divider()
    st.subheader("Status Baze Podataka")

    if st.session_state.db_initialized:
        try:
            from database import session_scope
            from database.models import LoadData, WeatherData, Holiday

            with session_scope() as session:
                load_count = session.query(LoadData).count()
                weather_count = session.query(WeatherData).count()
                holiday_count = session.query(Holiday).count()

            col1, col2, col3 = st.columns(3)
            col1.metric("Load zapisa", f"{load_count:,}")
            col2.metric("Weather zapisa", f"{weather_count:,}")
            col3.metric("Praznika", holiday_count)
        except Exception as e:
            st.error(f"Greška pri čitanju iz baze: {e}")


def render_training_tab():
    """Render the model training tab."""
    st.header("🧠 Trening Modela")
    st.markdown("Konfigurirajte hiperparametre i pokrenite trening neuronske mreže.")

    # Hyperparameters
    st.subheader("Hiperparametri")

    col1, col2 = st.columns(2)

    with col1:
        num_layers = st.slider("Broj skrivenih slojeva", min_value=1, max_value=5, value=2)
        neurons_per_layer = st.slider("Neurona po sloju", min_value=16, max_value=256, value=64, step=16)
        learning_rate = st.select_slider(
            "Learning rate",
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
            value=0.001
        )

    with col2:
        epochs = st.slider("Broj epoha", min_value=10, max_value=500, value=100, step=10)
        batch_size = st.select_slider(
            "Batch size",
            options=[16, 32, 64, 128, 256],
            value=64
        )
        sequence_length = st.slider(
            "Sequence length (sati unazad)",
            min_value=12, max_value=168, value=24, step=12,
            help="Koliko prethodnih sati koristi model za predikciju"
        )

    # Date range selection
    st.subheader("Period za Trening")

    # Get available date range from database
    from database import session_scope
    from database.models import LoadData
    from sqlalchemy import func

    min_date = None
    max_date = None

    try:
        with session_scope() as session:
            result = session.query(
                func.min(LoadData.datetime),
                func.max(LoadData.datetime)
            ).first()
            if result[0] and result[1]:
                min_date = result[0].date()
                max_date = result[1].date()
    except Exception as e:
        logger.warning(f"Could not get date range: {e}")

    if min_date and max_date:
        st.info(f"📅 Dostupni podaci: **{min_date.strftime('%d.%m.%Y')}** do **{max_date.strftime('%d.%m.%Y')}**")

        col1, col2 = st.columns(2)
        with col1:
            train_start = st.date_input(
                "Početak treninga",
                value=min_date,
                min_value=min_date,
                max_value=max_date
            )
        with col2:
            train_end = st.date_input(
                "Kraj treninga",
                value=max_date,
                min_value=min_date,
                max_value=max_date
            )
    else:
        st.warning("⚠️ Nema podataka u bazi. Prvo uvezite podatke na tabu 'Uvoz Podataka'.")
        col1, col2 = st.columns(2)
        with col1:
            train_start = st.date_input("Početak treninga", value=None, disabled=True)
        with col2:
            train_end = st.date_input("Kraj treninga", value=None, disabled=True)

    # Exclude holidays option
    exclude_holidays = st.checkbox("Isključi praznike iz trening skupa", value=True)

    st.divider()

    # Training button
    if st.button("🚀 Pokreni Trening", type="primary", use_container_width=True):
        if train_start and train_end:
            if train_start < train_end:
                from datetime import datetime, time as dt_time
                from services import TrainingService, TrainingConfig

                # Convert date to datetime
                start_dt = datetime.combine(train_start, dt_time.min)
                end_dt = datetime.combine(train_end, dt_time(23, 59, 59))

                # Create config
                config = TrainingConfig(
                    model_type="lstm",
                    hidden_size=neurons_per_layer,
                    num_layers=num_layers,
                    learning_rate=learning_rate,
                    epochs=epochs,
                    batch_size=batch_size,
                    sequence_length=sequence_length
                )

                # UI elements for progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                metrics_container = st.empty()

                # Progress callback
                def update_progress(epoch, total, train_loss, val_loss):
                    progress = epoch / total
                    progress_bar.progress(progress)
                    status_text.text(f"Epoha {epoch}/{total}")
                    metrics_container.text(f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

                try:
                    service = TrainingService()
                    result = service.train(
                        start_date=start_dt,
                        end_date=end_dt,
                        config=config,
                        progress_callback=update_progress
                    )

                    progress_bar.progress(1.0)
                    status_text.empty()
                    metrics_container.empty()

                    st.success("✅ Trening uspješno izvršen!")

                    # Show results
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Best Val Loss", f"{result.best_val_loss:.6f}")
                    col_b.metric("Epohe", result.epochs_trained)
                    col_c.metric("Vrijeme", f"{result.training_time:.1f}s")

                    st.info(f"Model sačuvan: {os.path.basename(result.model_path)}")
                    st.session_state.training_status = "completed"
                    st.session_state.model_loaded = True

                except Exception as e:
                    st.error(f"Greška pri treningu: {e}")
                    logger.error(f"Training failed: {e}")
            else:
                st.error("Početni datum mora biti pre krajnjeg!")
        else:
            st.error("Molimo izaberite datumski opseg za trening!")

    # Display current hyperparameters summary
    with st.expander("📋 Pregled konfiguracije"):
        st.json({
            "num_layers": num_layers,
            "neurons_per_layer": neurons_per_layer,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "sequence_length": sequence_length,
            "exclude_holidays": exclude_holidays
        })


def render_forecast_tab():
    """Render the forecast tab."""
    st.header("📈 Prognoza")
    st.markdown("Generirajte prognozu potrošnje električne energije na osnovu vremenskih podataka.")

    # Model selection
    st.subheader("Izbor Modela")

    models_dir = os.path.join(os.path.dirname(__file__), "models")
    if os.path.exists(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.pt')]
        if model_files:
            selected_model = st.selectbox("Izaberite model:", model_files)
        else:
            st.warning("Nema sačuvanih modela. Prvo trenirajte model.")
            selected_model = None
    else:
        st.warning("Folder 'models/' ne postoji. Prvo trenirajte model.")
        selected_model = None

    st.divider()

    # Forecast method selection
    st.subheader("Izvor Vremenskih Podataka")

    forecast_method = st.radio(
        "Izaberite izvor vremenskih podataka za prognozu:",
        ["📁 Iz baze podataka", "📤 Upload CSV fajla"],
        horizontal=True,
        help="Izaberite da li želite koristiti postojeće podatke iz baze ili upload-ovati nove vremenske podatke"
    )

    # Session state for forecast data
    if "forecast_df" not in st.session_state:
        st.session_state.forecast_df = None

    if forecast_method == "📁 Iz baze podataka":
        # Original method - from database
        st.markdown("**Prognoza iz postojećih podataka u bazi**")

        from database import session_scope
        from database.models import WeatherData
        from sqlalchemy import func

        weather_min_date = None
        weather_max_date = None

        try:
            with session_scope() as session:
                result = session.query(
                    func.min(WeatherData.datetime),
                    func.max(WeatherData.datetime)
                ).first()
                if result[0] and result[1]:
                    weather_min_date = result[0].date()
                    weather_max_date = result[1].date()
        except Exception as e:
            logger.warning(f"Could not get weather date range: {e}")

        col1, col2 = st.columns(2)

        with col1:
            if weather_min_date and weather_max_date:
                st.caption(f"Dostupni weather podaci: {weather_min_date.strftime('%d.%m.%Y')} - {weather_max_date.strftime('%d.%m.%Y')}")
                forecast_start = st.date_input(
                    "Početni datum prognoze",
                    value=weather_min_date,
                    min_value=weather_min_date,
                    max_value=weather_max_date,
                    key="forecast_start"
                )
            else:
                forecast_start = st.date_input("Početni datum prognoze", value=None, key="forecast_start")

        with col2:
            num_days = st.slider("Broj dana za prognozu", min_value=1, max_value=7, value=1)

        st.info(f"Prognoza će generisati {num_days * 24} satnih vrednosti")

        if st.button("🔮 Generiši Prognozu", type="primary", use_container_width=True, key="forecast_db"):
            if forecast_start and selected_model:
                from datetime import datetime, time as dt_time
                from services import InferenceService

                start_dt = datetime.combine(forecast_start, dt_time.min)

                progress_container = st.empty()
                progress_container.info("⏳ Generisanje prognoze...")

                try:
                    service = InferenceService()
                    service.load_model(selected_model)

                    forecast_df = service.predict(start_dt, num_days)

                    # Save to database
                    service.save_forecast_to_db(forecast_df, model_name=selected_model)

                    st.session_state.forecast_df = forecast_df
                    progress_container.empty()

                    st.success(f"✅ Prognoza generisana! ({len(forecast_df)} satnih vrednosti)")

                except Exception as e:
                    progress_container.empty()
                    st.error(f"Greška pri generisanju prognoze: {e}")
                    logger.error(f"Forecast failed: {e}")
            elif not selected_model:
                st.error("Molimo prvo trenirajte ili izaberite model!")
            else:
                st.error("Molimo izaberite početni datum!")

    else:
        # New method - upload weather file (CSV or Excel)
        st.markdown("**Upload vremenskih podataka za prognozu**")

        st.info("""
        📋 **Podržani formati:**
        - **Visual Crossing format** (isti kao podaci za trening) - automatski prepoznat
        - CSV ili Excel fajl sa kolonama: datetime, temp, feelslike, humidity, dew, windspeed, cloudcover, pressure/sealevelpressure

        ⚠️ Potrebno je minimum 24 sata podataka za generisanje prognoze.
        """)

        weather_file = st.file_uploader(
            "Izaberite fajl sa vremenskim podacima:",
            type=None,  # Accept all, validate by extension
            key="weather_forecast_uploader",
            help="CSV ili Excel fajl sa vremenskim podacima za budući period"
        )

        if weather_file:
            import pandas as pd

            # Visual Crossing weather column names (same format as training data)
            # Note: "name" column (location) may be split into 2 if unquoted "City, State"
            WEATHER_COLUMNS_25 = [
                "name", "datetime", "temp", "feelslike", "dew", "humidity",
                "precip", "precipprob", "precipcover", "preciptype", "snow",
                "snowdepth", "windgust", "windspeed", "winddir", "sealevelpressure",
                "cloudcover", "visibility", "solarradiation", "solarenergy",
                "uvindex", "severerisk", "conditions", "icon", "stations"
            ]

            # When location "City, State" is unquoted, it splits into 2 columns (26 total)
            WEATHER_COLUMNS_26 = [
                "name_city", "name_state", "datetime", "temp", "feelslike", "dew", "humidity",
                "precip", "precipprob", "precipcover", "preciptype", "snow",
                "snowdepth", "windgust", "windspeed", "winddir", "sealevelpressure",
                "cloudcover", "visibility", "solarradiation", "solarenergy",
                "uvindex", "severerisk", "conditions", "icon", "stations"
            ]

            def detect_header_needed(df):
                """Check if first row looks like data (no headers in file)."""
                if df.empty:
                    return False
                first_col = str(df.columns[0])
                # If first column name contains comma or date-like pattern, it's probably data
                if ',' in first_col or 'T' in first_col:
                    return True
                # Check if any column name looks like a datetime (YYYY-MM-DD pattern)
                for col in df.columns:
                    col_str = str(col)
                    if any(char.isdigit() for char in col_str) and '-' in col_str:
                        return True
                return False

            def detect_delimiter(file_obj):
                """Detect CSV delimiter (comma or semicolon)."""
                file_obj.seek(0)
                first_line = file_obj.readline()
                if isinstance(first_line, bytes):
                    first_line = first_line.decode('utf-8')
                file_obj.seek(0)
                # Count delimiters in first line
                comma_count = first_line.count(',')
                semicolon_count = first_line.count(';')
                return ';' if semicolon_count > comma_count else ','

            # Validate file extension
            valid_extensions = ('.csv', '.xlsx', '.xls')
            if not weather_file.name.lower().endswith(valid_extensions):
                st.error(f"⚠️ Nepodržan format fajla. Dozvoljeni formati: CSV, Excel (.xlsx, .xls)")
            else:
                try:
                    # Read based on file type
                    if weather_file.name.lower().endswith('.csv'):
                        # Detect delimiter first
                        delimiter = detect_delimiter(weather_file)
                        if delimiter == ';':
                            st.info("ℹ️ Detektovan CSV sa separatorom ';' (evropski format)")

                        weather_df = pd.read_csv(weather_file, sep=delimiter)

                        # Check if file has no headers (first row is data)
                        if detect_header_needed(weather_df):
                            # Re-read without header and assign column names
                            weather_file.seek(0)
                            weather_df = pd.read_csv(weather_file, sep=delimiter, header=None)
                            num_cols = len(weather_df.columns)

                            # Assign appropriate column names based on column count
                            if num_cols >= 26:
                                # Location was split (unquoted "City, State")
                                weather_df.columns = WEATHER_COLUMNS_26[:num_cols]
                                # Merge split location columns
                                weather_df["name"] = weather_df["name_city"] + ", " + weather_df["name_state"]
                                weather_df = weather_df.drop(columns=["name_city", "name_state"])
                            else:
                                weather_df.columns = WEATHER_COLUMNS_25[:num_cols]

                            st.info("ℹ️ Detektovan fajl bez zaglavlja - dodeljene standardne kolone")
                    else:
                        # Check available sheets
                        weather_file.seek(0)
                        xl = pd.ExcelFile(weather_file)
                        sheet_names = xl.sheet_names

                        if len(sheet_names) > 1:
                            st.info(f"ℹ️ Excel fajl ima {len(sheet_names)} sheet-ova: {sheet_names}")

                        # Read first sheet
                        weather_df = pd.read_excel(xl, sheet_name=0)

                        def is_location_split(df):
                            """Check if first two columns are split location (City, State)."""
                            if len(df.columns) < 3:
                                return False
                            # Check if column 1 looks like state abbreviation (2 letters)
                            # and column 2 looks like datetime
                            first_val = str(df.iloc[0, 0]) if len(df) > 0 else ""
                            second_val = str(df.iloc[0, 1]) if len(df) > 0 else ""
                            third_val = str(df.iloc[0, 2]) if len(df) > 0 else ""

                            # State abbreviation is typically 2-3 chars, datetime has 'T' or '-'
                            is_state = len(second_val.strip()) <= 3 and second_val.strip().isalpha()
                            is_datetime = 'T' in third_val or ('-' in third_val and any(c.isdigit() for c in third_val))

                            return is_state and is_datetime

                        # Check if data is in single column (CSV pasted into Excel)
                        if len(weather_df.columns) == 1:
                            st.info("ℹ️ Detektovan Excel sa podacima u jednoj koloni - parsiram kao CSV...")

                            # Get the single column name and values
                            col_name = weather_df.columns[0]
                            all_values = [col_name] + weather_df[col_name].astype(str).tolist()

                            # Parse as CSV
                            import io
                            csv_text = '\n'.join(all_values)
                            weather_df = pd.read_csv(io.StringIO(csv_text), header=None)
                            num_cols = len(weather_df.columns)

                            # Check if location was split (regardless of total column count)
                            if is_location_split(weather_df):
                                # Build column names for split location case
                                split_cols = ["name_city", "name_state", "datetime", "temp", "feelslike", "dew", "humidity",
                                             "precip", "precipprob", "precipcover", "preciptype", "snow",
                                             "snowdepth", "windgust", "windspeed", "winddir", "sealevelpressure",
                                             "cloudcover", "visibility", "solarradiation", "solarenergy",
                                             "uvindex", "severerisk", "conditions", "icon", "stations"]
                                weather_df.columns = split_cols[:num_cols]
                                weather_df["name"] = weather_df["name_city"] + ", " + weather_df["name_state"]
                                weather_df = weather_df.drop(columns=["name_city", "name_state"])
                            else:
                                weather_df.columns = WEATHER_COLUMNS_25[:num_cols]

                        # Check if file has no headers (normal multi-column Excel)
                        elif detect_header_needed(weather_df):
                            weather_file.seek(0)
                            weather_df = pd.read_excel(weather_file, header=None)
                            num_cols = len(weather_df.columns)

                            # Assign appropriate column names based on column count
                            if num_cols >= 26:
                                # Location was split (unquoted "City, State")
                                weather_df.columns = WEATHER_COLUMNS_26[:num_cols]
                                weather_df["name"] = weather_df["name_city"] + ", " + weather_df["name_state"]
                                weather_df = weather_df.drop(columns=["name_city", "name_state"])
                            else:
                                weather_df.columns = WEATHER_COLUMNS_25[:num_cols]

                            st.info("ℹ️ Detektovan fajl bez zaglavlja - dodeljene standardne kolone")

                    # Map column names to what inference service expects
                    column_mapping = {
                        "sealevelpressure": "pressure"
                    }
                    weather_df = weather_df.rename(columns=column_mapping)

                    st.success(f"✓ Učitano {len(weather_df)} redova vremenskih podataka")

                    # Show preview
                    with st.expander("Pregled učitanih podataka"):
                        st.dataframe(weather_df.head(10))

                    # Show available columns
                    st.caption(f"Dostupne kolone ({len(weather_df.columns)}): {', '.join(weather_df.columns.tolist())}")

                    if "datetime" not in weather_df.columns:
                        st.error("⚠️ Fajl mora imati kolonu 'datetime'!")

                        # Show diagnostic info
                        with st.expander("🔍 Dijagnostika - Sadržaj fajla"):
                            st.write(f"Broj kolona: {len(weather_df.columns)}")
                            st.write(f"Broj redova: {len(weather_df)}")
                            st.write("Prvih 5 redova:")
                            st.dataframe(weather_df.head())

                            # Check for common datetime column name variations
                            datetime_variations = ['datetime', 'date', 'time', 'timestamp', 'Date', 'Time', 'DateTime', 'Timestamp', 'datum', 'Datum']
                            found_variations = [col for col in weather_df.columns if col in datetime_variations]
                            if found_variations:
                                st.info(f"Pronađene slične kolone: {found_variations}")
                    else:
                        if st.button("🔮 Generiši Prognozu iz Upload-a", type="primary", use_container_width=True, key="forecast_upload"):
                            if selected_model:
                                from services import InferenceService

                                progress_container = st.empty()
                                progress_container.info("⏳ Generisanje prognoze iz upload-ovanih podataka...")

                                try:
                                    service = InferenceService()
                                    service.load_model(selected_model)

                                    forecast_df = service.predict_from_weather_df(weather_df)

                                    # Save to database
                                    service.save_forecast_to_db(forecast_df, model_name=selected_model)

                                    st.session_state.forecast_df = forecast_df
                                    progress_container.empty()

                                    st.success(f"✅ Prognoza generisana! ({len(forecast_df)} satnih vrednosti)")

                                except Exception as e:
                                    progress_container.empty()
                                    st.error(f"Greška pri generisanju prognoze: {e}")
                                    logger.error(f"Forecast from upload failed: {e}")
                            else:
                                st.error("Molimo prvo izaberite model!")

                except Exception as e:
                    st.error(f"Greška pri čitanju fajla: {e}")

    st.divider()

    # Export and preview section
    col1, col2 = st.columns(2)

    with col1:
        if st.button("💾 Eksportuj CSV", use_container_width=True):
            if st.session_state.forecast_df is not None:
                from services import InferenceService

                service = InferenceService()
                filepath = service.export_forecast_csv(st.session_state.forecast_df)
                st.success(f"✅ Eksportovano u: {os.path.basename(filepath)}")
            else:
                st.warning("Nema prognoze za eksport. Prvo generirajte prognozu.")

    with col2:
        if st.session_state.forecast_df is not None:
            csv_data = st.session_state.forecast_df.to_csv(index=False)
            st.download_button(
                label="⬇️ Preuzmi CSV",
                data=csv_data,
                file_name="prognoza.csv",
                mime="text/csv",
                use_container_width=True
            )

    # Preview area
    st.subheader("Pregled Prognoze")

    if st.session_state.forecast_df is not None:
        df = st.session_state.forecast_df

        # Show table
        st.dataframe(
            df.rename(columns={
                "datetime": "Datum i vrijeme",
                "predicted_load_mw": "Prognozirano opterećenje (MW)"
            }),
            use_container_width=True
        )

        # Show chart
        import plotly.express as px
        fig = px.line(
            df,
            x="datetime",
            y="predicted_load_mw",
            title="Prognoza opterećenja",
            labels={"datetime": "Datum i vrijeme", "predicted_load_mw": "Opterećenje (MW)"}
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Ovde će biti prikazana tabela i grafikon prognoze nakon generisanja.")


def render_display_tab():
    """Render the display/evaluation tab."""
    st.header("📊 Prikaz i Evaluacija")
    st.markdown("Pregledajte generisane prognoze i evaluirajte njihovu tačnost.")

    # Get available forecasts from database
    from database import session_scope
    from database.models import Forecast, LoadData
    from sqlalchemy import func, distinct
    from datetime import datetime, timedelta
    from services import InferenceService
    import numpy as np
    import pandas as pd

    # Query available forecast runs (grouped by model and approximate creation time)
    available_forecasts = []

    try:
        with session_scope() as session:
            # Get distinct forecast runs by model_name and date range
            # Group forecasts that were created within 1 minute of each other
            all_forecasts = session.query(
                Forecast.model_name,
                func.min(Forecast.target_datetime).label('start_dt'),
                func.max(Forecast.target_datetime).label('end_dt'),
                func.min(Forecast.created_at).label('created_at'),
                func.count(Forecast.id).label('record_count')
            ).group_by(
                Forecast.model_name,
                # Group by date part of created_at (forecasts created same day are one run)
                func.date(Forecast.created_at)
            ).order_by(
                func.min(Forecast.created_at).desc()
            ).all()

            for f in all_forecasts:
                model_display = f.model_name or "Nepoznat model"
                # Truncate long model names for display
                if len(model_display) > 40:
                    model_display = model_display[:37] + "..."

                date_range = f"{f.start_dt.strftime('%d.%m.%Y %H:%M')} - {f.end_dt.strftime('%d.%m.%Y %H:%M')}"
                created = f.created_at.strftime('%d.%m.%Y %H:%M') if f.created_at else "N/A"

                available_forecasts.append({
                    'display': f"[{created}] {model_display} ({f.record_count} sati) - {date_range}",
                    'model_name': f.model_name,
                    'start_dt': f.start_dt,
                    'end_dt': f.end_dt,
                    'created_at': f.created_at,
                    'record_count': f.record_count
                })
    except Exception as e:
        logger.warning(f"Could not fetch available forecasts: {e}")

    # Display available forecasts
    st.subheader("Dostupne Prognoze")

    if not available_forecasts:
        st.info("Nema sačuvanih prognoza. Generirajte prognozu na tabu 'Prognoza'.")
    else:
        st.success(f"Pronađeno {len(available_forecasts)} sačuvanih prognoza")

        # Selectbox for forecast selection
        forecast_options = ["-- Izaberite prognozu --"] + [f['display'] for f in available_forecasts]
        selected_idx = st.selectbox(
            "Izaberite prognozu za prikaz:",
            range(len(forecast_options)),
            format_func=lambda x: forecast_options[x],
            key="forecast_selector"
        )

        if selected_idx > 0:
            # User selected a forecast
            selected_forecast = available_forecasts[selected_idx - 1]

            # Load forecast data
            with session_scope() as session:
                # Get all forecasts for this run (same model and same creation date)
                query = session.query(Forecast).filter(
                    Forecast.model_name == selected_forecast['model_name'],
                    func.date(Forecast.created_at) == func.date(selected_forecast['created_at'])
                ).order_by(Forecast.target_datetime)

                records = query.all()

                forecast_df = pd.DataFrame([{
                    "datetime": r.target_datetime,
                    "predicted_load_mw": r.predicted_load_mw,
                    "actual_load_mw": r.actual_load_mw,
                    "model_name": r.model_name
                } for r in records])

            if not forecast_df.empty:
                st.session_state.display_df = forecast_df

                # Calculate metrics
                service = InferenceService()
                mape = service.calculate_mape(forecast_df)
                st.session_state.mape = mape

                # Also calculate MAE if actuals available
                if 'actual_load_mw' in forecast_df.columns:
                    # Get actuals from LoadData if not in forecast
                    min_dt = forecast_df["datetime"].min()
                    max_dt = forecast_df["datetime"].max()

                    with session_scope() as session:
                        load_records = session.query(LoadData).filter(
                            LoadData.datetime >= min_dt,
                            LoadData.datetime <= max_dt
                        ).all()

                        if load_records:
                            actual_df = pd.DataFrame([{
                                "datetime": r.datetime,
                                "actual_load_mw": r.load_mw
                            } for r in load_records])

                            merged = pd.merge(forecast_df, actual_df, on="datetime", how="inner", suffixes=('', '_actual'))

                            if not merged.empty and 'actual_load_mw_actual' in merged.columns:
                                actual = merged["actual_load_mw_actual"].values
                                predicted = merged["predicted_load_mw"].values
                                mae = np.mean(np.abs(actual - predicted))
                                rmse = np.sqrt(np.mean((actual - predicted) ** 2))
                                st.session_state.mae = mae
                                st.session_state.rmse = rmse

                                # Update display_df with actual values
                                forecast_df = pd.merge(
                                    forecast_df[['datetime', 'predicted_load_mw', 'model_name']],
                                    actual_df,
                                    on="datetime",
                                    how="left"
                                )
                                st.session_state.display_df = forecast_df

    st.divider()

    # Display forecasts
    st.subheader("Prognozirane Vrednosti")

    if "display_df" in st.session_state and st.session_state.display_df is not None:
        df = st.session_state.display_df

        # Show summary info
        col_info1, col_info2, col_info3 = st.columns(3)
        col_info1.metric("Broj sati", len(df))
        col_info2.metric("Od", df["datetime"].min().strftime('%d.%m.%Y %H:%M'))
        col_info3.metric("Do", df["datetime"].max().strftime('%d.%m.%Y %H:%M'))

        # Show table
        display_cols = {
            "datetime": "Datum i vrijeme",
            "predicted_load_mw": "Prognoza (MW)",
            "actual_load_mw": "Ostvareno (MW)"
        }

        # Only show columns that exist
        cols_to_show = ["datetime", "predicted_load_mw"]
        if "actual_load_mw" in df.columns and df["actual_load_mw"].notna().any():
            cols_to_show.append("actual_load_mw")

        st.dataframe(
            df[cols_to_show].rename(columns=display_cols),
            use_container_width=True,
            height=400
        )

        # Show chart with both forecast and actual
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df["datetime"], y=df["predicted_load_mw"],
            mode="lines", name="Prognoza",
            line=dict(color='blue')
        ))

        if "actual_load_mw" in df.columns and df["actual_load_mw"].notna().any():
            fig.add_trace(go.Scatter(
                x=df["datetime"], y=df["actual_load_mw"],
                mode="lines", name="Ostvareno",
                line=dict(color='green')
            ))

        fig.update_layout(
            title="Prognoza vs Ostvareno opterećenje",
            xaxis_title="Datum i vrijeme",
            yaxis_title="Opterećenje (MW)",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Statistics
        st.subheader("Statistika Prognoze")
        col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
        col_stat1.metric("Min", f"{df['predicted_load_mw'].min():.1f} MW")
        col_stat2.metric("Max", f"{df['predicted_load_mw'].max():.1f} MW")
        col_stat3.metric("Prosek", f"{df['predicted_load_mw'].mean():.1f} MW")
        col_stat4.metric("Std Dev", f"{df['predicted_load_mw'].std():.1f} MW")

    else:
        st.info("Izaberite prognozu iz liste iznad za prikaz podataka.")

    st.divider()

    # Evaluation section
    st.subheader("Evaluacija Modela")

    mape_value = st.session_state.get("mape", None)
    mae_value = st.session_state.get("mae", None)
    rmse_value = st.session_state.get("rmse", None)

    col1, col2, col3 = st.columns(3)

    if mape_value is not None:
        col1.metric("MAPE", f"{mape_value:.2f}%", help="Mean Absolute Percentage Error - prosečna procentualna greška")
    else:
        col1.metric("MAPE", "- %", help="Mean Absolute Percentage Error (potrebni stvarni podaci)")

    if mae_value is not None:
        col2.metric("MAE", f"{mae_value:.1f} MW", help="Mean Absolute Error - prosečna apsolutna greška")
    else:
        col2.metric("MAE", "- MW", help="Mean Absolute Error (potrebni stvarni podaci)")

    if rmse_value is not None:
        col3.metric("RMSE", f"{rmse_value:.1f} MW", help="Root Mean Square Error - korenska srednja kvadratna greška")
    else:
        col3.metric("RMSE", "- MW", help="Root Mean Square Error (potrebni stvarni podaci)")

    # Add info about metrics
    if mape_value is not None or mae_value is not None:
        with st.expander("ℹ️ O metrikama evaluacije"):
            st.markdown("""
            - **MAPE (Mean Absolute Percentage Error)**: Prosečna procentualna greška prognoze. Niža vrednost = bolja prognoza.
            - **MAE (Mean Absolute Error)**: Prosečna apsolutna greška u MW. Pokazuje koliko MW u proseku prognoza odstupa od stvarnih vrednosti.
            - **RMSE (Root Mean Square Error)**: Korenska srednja kvadratna greška. Više penalizuje velike greške od MAE.

            *Napomena: Metrike se računaju samo ako postoje stvarni podaci o potrošnji za prognozirani period.*
            """)


def main():
    """Main application entry point."""
    # Page configuration
    st.set_page_config(
        page_title="Load Forecasting App",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="collapsed"
    )

    # Initialize session state
    init_session_state()

    # Initialize database
    initialize_database()

    # Application title
    st.title("⚡ Prognoza Potrošnje Električne Energije")
    st.markdown("---")

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📥 Uvoz Podataka",
        "🧠 Trening",
        "📈 Prognoza",
        "📊 Prikaz"
    ])

    with tab1:
        render_import_tab()

    with tab2:
        render_training_tab()

    with tab3:
        render_forecast_tab()

    with tab4:
        render_display_tab()

    # Footer
    st.markdown("---")
    st.caption("Load Forecasting Application v1.0 | Neural Network Based")


if __name__ == "__main__":
    main()
