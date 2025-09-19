# AgriForecaster - AI Crop Demand Prediction Platform

## Overview

AgriForecaster is a comprehensive AI-powered agricultural forecasting platform built with Streamlit. The application provides farmers, traders, and agricultural stakeholders with advanced analytics for crop demand prediction, market trend analysis, and supply-demand matching. The platform integrates machine learning models, data visualization, and market intelligence to support informed decision-making in agricultural markets.

Key features include:
- Real-time crop demand forecasting using ML models
- Market trend analysis with AI-powered insights
- Oversupply risk prediction and mitigation
- Farmer-consumer matching platform
- Multi-crop comparison and analysis
- Interactive data visualization and dashboards

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application with multi-page navigation
- **UI Components**: Sidebar-based navigation with pages for Dashboard, Market Analysis, Demand Forecasting, Data Input, Multi-Crop Comparison, Oversupply Prediction, and Demand-Supply Matching
- **Visualization**: Plotly-based interactive charts and graphs for data presentation
- **State Management**: Streamlit's native caching system (@st.cache_resource) for component initialization

### Backend Architecture
- **Modular Design**: Component-based architecture with separate modules for specific functionalities
- **Core Components**:
  - `APYDataLoader`: Agricultural Production Yield data management
  - `DataProcessor`: Market data processing and analysis utilities
  - `AIAnalyzer`: AI-powered market trend analysis
  - `CropForecaster`: ML-based demand forecasting engine
  - `OversupplyPredictor`: Risk assessment for crop oversupply
  - `DemandSupplyMatcher`: Platform for connecting farmers with consumers
  - `MarketDataManager`: Historical market data management
  - `Visualizer`: Chart and graph generation utilities

### Machine Learning Pipeline
- **Models**: RandomForest and LSTM neural networks for forecasting
- **Data Processing**: StandardScaler and MinMaxScaler for feature normalization
- **Libraries**: scikit-learn for traditional ML, TensorFlow/Keras for deep learning
- **Model Persistence**: joblib for model serialization and storage
- **Feature Engineering**: Time-series analysis, seasonal decomposition, and trend analysis

### Data Storage Strategy
- **Primary Storage**: JSON-based file system for data persistence
- **Data Organization**: Structured directories (`data/`, `models/`) for different data types
- **Caching Strategy**: In-memory caching for processed data and model predictions
- **Backup Support**: PostgreSQL database integration (DatabaseManager) as optional enhancement

### Geographic Services
- **Geocoding**: Nominatim (OpenStreetMap) for location services
- **Distance Calculation**: geopy library for proximity-based matching
- **Mapping**: Plotly integration for interactive geographic visualizations

## External Dependencies

### Core Framework Dependencies
- **Streamlit**: Web application framework for interactive dashboards
- **Pandas**: Data manipulation and analysis library
- **NumPy**: Numerical computing and array operations
- **Plotly**: Interactive visualization and charting library

### Machine Learning Stack
- **scikit-learn**: Traditional machine learning algorithms and preprocessing
- **TensorFlow/Keras**: Deep learning framework for LSTM models
- **Prophet**: Time series forecasting (Facebook's Prophet library)
- **SciPy**: Scientific computing and statistical analysis

### Data and API Integration
- **USDA NASS API**: Agricultural statistics and crop production data
- **OpenAI API**: AI-powered market analysis and insights generation
- **Requests**: HTTP client for external API communications

### Geographic and Location Services
- **geopy**: Geocoding and distance calculation services
- **Nominatim**: OpenStreetMap-based geocoding service

### Database Support
- **PostgreSQL**: Optional relational database for enhanced data persistence
- **SQLAlchemy**: Database ORM for PostgreSQL integration
- **psycopg2**: PostgreSQL adapter for Python

### Utility Libraries
- **joblib**: Model serialization and parallel processing
- **warnings**: Error and warning management
- **json**: JSON data serialization and deserialization
- **os**: Operating system interface for file management
- **datetime**: Date and time manipulation utilities

### Development and Deployment
- **Python 3.x**: Core runtime environment
- **Environment Variables**: Configuration management for API keys and database URLs
- **File System**: JSON-based data persistence with directory structure organization
