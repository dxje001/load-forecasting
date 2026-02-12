# ⚡ Load Forecasting Application

A production-ready electricity load forecasting system using deep learning (LSTM neural networks with attention mechanism) for time series prediction. Built with PyTorch and Streamlit for an interactive web interface.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This application forecasts electricity load consumption for New York City using advanced deep learning techniques. It combines weather data with historical load patterns to provide accurate hourly predictions up to 7 days ahead.

**Key Highlights:**
- **Best Model Accuracy:** MAPE 2.85% (weather-only model)
- **Full Model Accuracy:** MAPE 1.20% (with lag features)
- **Architecture:** Bidirectional LSTM with attention mechanism
- **Interactive UI:** Streamlit-based web interface for training, forecasting, and evaluation

## ✨ Features

### Core Functionality
- **Data Import:** Automated CSV data ingestion for load and weather data
- **Model Training:** Configurable neural network training with hyperparameter tuning
- **Forecasting:** Generate hourly predictions for 1-7 days ahead
- **Evaluation:** Comprehensive metrics (MAPE, MAE, RMSE) with visualization
- **Export:** CSV export of forecasts for further analysis

### Advanced Features
- **Multiple Model Types:**
  - Weather-Only Model (for deployment with weather forecasts)
  - Full Model (includes historical load lag features)
  - Standard LSTM, Improved LSTM with Attention, and MLP architectures

- **Rich Feature Engineering:**
  - Weather features: temperature, humidity, wind speed, cloud cover, pressure
  - Calendar features: hour, day of week, month, seasonality
  - Cyclical encoding for temporal patterns
  - Holiday detection and encoding
  - Temperature degree days (heating/cooling)

- **Training Optimization:**
  - Early stopping to prevent overfitting
  - Bidirectional LSTM for context-aware predictions
  - Layer normalization for training stability
  - Attention mechanism to focus on relevant time steps
  - Dropout regularization
  - Configurable batch size and learning rate

### User Interface
- **Multi-tab Streamlit Interface:**
  - 📥 **Data Import:** Upload or select training data from folders
  - 🧠 **Training:** Configure and train models with real-time progress
  - 📈 **Forecasting:** Generate predictions from database or uploaded weather files
  - 📊 **Evaluation:** View and analyze saved forecasts with interactive charts

## 🏗️ Architecture

### Neural Network Architecture

```
ImprovedLSTM (Best Model):
├── Input Layer (37 features)
├── Bidirectional LSTM (3 layers, 96 hidden units)
├── Layer Normalization
├── Attention Mechanism
│   ├── Linear(192 → 96)
│   ├── Tanh Activation
│   ├── Linear(96 → 1)
│   └── Softmax
├── Fully Connected Layers
│   ├── Linear(192 → 96) + ReLU + Dropout(0.2)
│   ├── Linear(96 → 48) + ReLU + Dropout(0.2)
│   └── Linear(48 → 1)
└── Output (predicted load in MW)
```

### Technology Stack

**Backend:**
- PyTorch (neural networks)
- SQLAlchemy (database ORM)
- Pandas & NumPy (data processing)
- Scikit-learn (preprocessing, scaling)

**Frontend:**
- Streamlit (web UI)
- Plotly (interactive visualizations)

**Database:**
- SQLite (data storage)

**Data Sources:**
- NYC Independent System Operator (NYISO) load data
- Visual Crossing weather data

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- Git

### Setup Steps

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/load-forecasting.git
cd load-forecasting
```

2. **Create a virtual environment:**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Initialize the database:**
```bash
python -c "from src.database import init_database; init_database()"
```

## 📖 Usage

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

### Quick Start Guide

#### 1. Import Training Data

Navigate to the **📥 Uvoz Podataka** tab:
- Select your data folder containing:
  - `NYS Load Data/` (CSV files with load data)
  - `NYS Weather Data/` (CSV files with weather data)
  - Holiday Excel file
- Click **"Pokreni Uvoz"** to import

#### 2. Train a Model

Navigate to the **🧠 Trening** tab:
- Configure hyperparameters:
  - Hidden layers: 2-5
  - Neurons per layer: 16-256
  - Learning rate: 0.0001-0.01
  - Epochs: 10-500
  - Batch size: 16-256
  - Sequence length: 12-168 hours
- Select training date range
- Click **"Pokreni Trening"**

#### 3. Generate Forecasts

Navigate to the **📈 Prognoza** tab:
- Select a trained model from the dropdown
- Choose data source:
  - From database (historical data)
  - Upload weather CSV file (for future predictions)
- Click **"Generiši Prognozu"**
- Export results to CSV if needed

#### 4. Evaluate Performance

Navigate to the **📊 Prikaz** tab:
- Select a saved forecast from the dropdown
- View metrics (MAPE, MAE, RMSE)
- Analyze interactive charts comparing predicted vs actual load
- Review statistics (min, max, mean, std dev)

### Command-Line Testing

Test a trained model with weather data:

```bash
python test_model.py
```

Edit the script to specify:
- Model path
- Preprocessor path
- Weather CSV file path

### Training Multiple Iterations

Run automated training with different hyperparameters:

```bash
python -u train_iterations.py
```

This will train 3 model iterations with different configurations.

## 📊 Model Performance

### Best Models (Tested on validation data)

| Model | Type | MAPE | MAE | Configuration |
|-------|------|------|-----|---------------|
| Weather Iter 3 | Weather-only | 2.85% | 196.8 MW | hidden=96, layers=3, seq=36 |
| Full Iter 2 | Full (with lags) | 1.20% | - | hidden=64, layers=3, seq=48 |
| Full Iter 3 | Full (with lags) | 1.26% | 91.6 MW | hidden=96, layers=3, seq=36 |

**Model Selection for Deployment:**
- **Weather-Only Model (Iter 3):** Use when only weather forecasts are available
- **Full Model (Iter 2/3):** Use when historical load data is available

### Feature Importance

The model considers 37 features including:
- **Weather:** temperature, feels-like, humidity, dew point, wind speed, cloud cover, pressure
- **Calendar:** hour, day of week, month, day of year
- **Temporal Patterns:** cyclical encoding (sin/cos) for hour, day, month
- **Special Days:** weekends, holidays
- **Time of Day:** morning, daytime, evening flags
- **Temperature Effects:** heating/cooling degree days

## 📁 Project Structure

```
load-forecasting/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── src/                        # Source code
│   ├── __init__.py
│   ├── database/              # Database models and utilities
│   │   ├── __init__.py
│   │   ├── models.py          # SQLAlchemy models
│   │   └── database.py        # Database connection and session management
│   │
│   ├── services/              # Business logic
│   │   ├── __init__.py
│   │   ├── model.py           # Neural network architectures
│   │   ├── training_service.py    # Model training
│   │   ├── inference_service.py   # Forecasting and prediction
│   │   ├── preprocessing_service.py  # Data preprocessing
│   │   ├── advanced_preprocessing.py # Advanced feature engineering
│   │   └── etl_service.py     # Data import and ETL
│   │
│   └── utils/                 # Utility functions
│       ├── __init__.py
│       └── logging_config.py  # Logging configuration
│
├── models/                    # Saved trained models
│   ├── model_weather_iter3_*.pt
│   ├── preprocessor_weather_iter3_*.pkl
│   └── ...
│
├── exports/                   # Exported forecasts (CSV)
├── logs/                      # Application logs
├── data/                      # SQLite database
│   └── load_forecasting.db
│
├── Training Data/             # Training datasets (not in repo)
│   ├── NYS Load Data/
│   ├── NYS Weather Data/
│   └── Holidays.xlsx
│
├── test_model.py              # Model testing script
├── train_iterations.py        # Automated training script
└── train_both_models.py       # Train weather-only and full models
```

## ⚙️ Configuration

### Database Configuration

The database is automatically created at `data/load_forecasting.db`. To reset:

```python
from src.database import init_database
init_database(reset=True)
```

### Model Hyperparameters

Default configuration in `TrainingConfig`:

```python
TrainingConfig(
    model_type="lstm",           # "lstm", "improved_lstm", or "mlp"
    hidden_size=64,              # LSTM hidden units
    num_layers=2,                # Number of LSTM layers
    dropout=0.2,                 # Dropout rate
    learning_rate=0.001,         # Adam optimizer learning rate
    batch_size=64,               # Training batch size
    epochs=100,                  # Maximum epochs
    sequence_length=24,          # Hours of historical data
    validation_split=0.2,        # 20% validation data
    early_stopping_patience=10,  # Early stopping patience
    bidirectional=False,         # Bidirectional LSTM
    weight_decay=0.0             # L2 regularization
)
```

### Logging

Logs are written to `logs/app.log`. Configure in `src/utils/logging_config.py`.

## 🔧 Advanced Usage

### Training Custom Models

```python
from src.services import TrainingService, TrainingConfig
from datetime import datetime

config = TrainingConfig(
    model_type="improved_lstm",
    hidden_size=128,
    num_layers=3,
    sequence_length=48,
    bidirectional=True,
    epochs=200
)

service = TrainingService()
result = service.train(
    start_date=datetime(2020, 1, 1),
    end_date=datetime(2023, 12, 31),
    config=config
)

print(f"Model saved: {result.model_path}")
print(f"Best validation loss: {result.best_val_loss}")
```

### Generating Forecasts Programmatically

```python
from src.services import InferenceService
from datetime import datetime

service = InferenceService()
service.load_model("model_weather_iter3_20260125_162808.pt")

forecast_df = service.predict(
    start_date=datetime(2024, 1, 1),
    num_days=7
)

print(forecast_df.head())
```

### Custom Feature Engineering

Extend `AdvancedPreprocessor` in `src/services/advanced_preprocessing.py` to add custom features.

## 🧪 Testing

Run unit tests:

```bash
pytest tests/
```

Test model with sample data:

```bash
python test_model.py
```

## 📈 Future Improvements

- [ ] Add ensemble methods (combine multiple models)
- [ ] Implement learning rate scheduling
- [ ] Add gradient clipping for training stability
- [ ] Support for multiple zones/regions
- [ ] Real-time data ingestion pipeline
- [ ] API endpoint for forecasts
- [ ] Docker containerization
- [ ] Probabilistic forecasting (prediction intervals)
- [ ] Model interpretability (SHAP values)
- [ ] Automated hyperparameter tuning (Optuna)

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Your Name** - *Initial work* - [YourGitHub](https://github.com/yourusername)

## 🙏 Acknowledgments

- NYISO for providing electricity load data
- Visual Crossing for weather data
- PyTorch team for the excellent deep learning framework
- Streamlit for the intuitive web framework

## 📞 Contact

For questions or support, please open an issue on GitHub or contact [your.email@example.com](mailto:your.email@example.com).

---

**Note:** This project was developed as part of a Master's thesis on time series forecasting using deep learning.
