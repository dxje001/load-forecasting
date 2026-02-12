# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-02-12

### Added
- Initial release of Load Forecasting Application
- LSTM-based neural network models for electricity load forecasting
- ImprovedLSTM architecture with attention mechanism and layer normalization
- Bidirectional LSTM support
- Multi-tab Streamlit web interface:
  - Data import from CSV files
  - Model training with real-time progress
  - Forecast generation from database or uploaded weather data
  - Evaluation dashboard with saved forecasts
- Database integration with SQLAlchemy (SQLite)
- Comprehensive feature engineering:
  - Weather features (temperature, humidity, wind, cloud cover, pressure)
  - Calendar features (hour, day, month, seasonality)
  - Cyclical encoding for temporal patterns
  - Holiday detection
  - Temperature degree days
- Model persistence and versioning
- CSV export functionality
- Interactive Plotly visualizations
- Comprehensive logging system
- Early stopping during training
- Validation split for model evaluation
- Multiple evaluation metrics (MAPE, MAE, RMSE)

### Models
- Weather-Only Model: MAPE 2.85% (Iteration 3)
- Full Model with Lag Features: MAPE 1.20% (Iteration 2)

### Documentation
- Complete README with installation and usage instructions
- Contributing guidelines (CONTRIBUTING.md)
- MIT License
- Project structure documentation

### Performance
- Best weather-only model achieves 2.85% MAPE
- Full model achieves 1.20% MAPE with historical lag features
- Supports sequence lengths from 12 to 168 hours
- Configurable hyperparameters for optimization

### Known Issues
- Large model files not suitable for git (use Git LFS if needed)
- Training data not included in repository (too large)

## [Unreleased]

### Planned Features
- Ensemble model combining multiple predictions
- Learning rate scheduling
- Gradient clipping for training stability
- API endpoint for programmatic access
- Docker containerization
- Automated hyperparameter tuning with Optuna
- Probabilistic forecasting with prediction intervals
- Model interpretability with SHAP values
- Support for multiple geographic zones
- Real-time data ingestion pipeline

---

**Note:** For detailed changes in each version, see the [commit history](https://github.com/yourusername/load-forecasting/commits/main).
