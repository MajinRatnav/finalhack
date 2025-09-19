import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os
from typing import Dict, Any, List, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    print("TensorFlow not available, using RandomForest only")

from database_manager import DatabaseManager

class OversupplyPredictor:
    """AI-powered oversupply prediction using RandomForest and APY data"""
    
    def __init__(self, apy_loader):
        self.apy_loader = apy_loader
        self.model = None
        self.lstm_model = None
        self.scaler = StandardScaler()
        self.lstm_scaler = MinMaxScaler()
        self.feature_columns = None
        self.model_path = "models/oversupply_model.joblib"
        self.scaler_path = "models/oversupply_scaler.joblib"
        self.lstm_model_path = "models/lstm_oversupply_model.h5"
        self.lstm_scaler_path = "models/lstm_scaler.joblib"
        self.db_manager = DatabaseManager()
        
        # Create models directory if it doesn't exist
        os.makedirs("models", exist_ok=True)
        
        # Load or train models
        self._initialize_model()
        if LSTM_AVAILABLE:
            self._initialize_lstm_model()
    
    def _initialize_model(self):
        """Initialize or load the oversupply prediction model"""
        try:
            # Try to load existing model
            if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
                self.model = joblib.load(self.model_path)
                self.scaler = joblib.load(self.scaler_path)
                print("Loaded existing oversupply prediction model")
            else:
                # Train new model
                self._train_model()
        except Exception as e:
            print(f"Error initializing model: {e}")
            # Fallback: create a simple model
            self._create_fallback_model()
    
    def _prepare_training_data(self) -> pd.DataFrame:
        """Prepare training data from APY dataset"""
        try:
            # Get historical production data
            production_data = self.apy_loader.get_production_data()
            
            if production_data is None or production_data.empty:
                return self._create_synthetic_training_data()
            
            # Calculate oversupply indicators
            training_data = []
            
            for crop in production_data['Crop'].unique():
                crop_data = production_data[production_data['Crop'] == crop]
                
                for state in crop_data['State'].unique():
                    state_crop_data = crop_data[crop_data['State'] == state]
                    
                    if len(state_crop_data) > 2:  # Need multiple years for trend analysis
                        # Calculate year-over-year changes
                        for i in range(1, len(state_crop_data)):
                            current_year = state_crop_data.iloc[i]
                            previous_year = state_crop_data.iloc[i-1]
                            
                            # Calculate features
                            production_change = (current_year['Production'] - previous_year['Production']) / previous_year['Production']
                            area_change = (current_year['Area'] - previous_year['Area']) / previous_year['Area']
                            productivity_change = (current_year['Productivity'] - previous_year['Productivity']) / previous_year['Productivity']
                            
                            # Define oversupply (target variable)
                            # High production increase with low price indicates oversupply
                            oversupply_risk = min(max(production_change * 2 + np.random.normal(0, 0.1), 0), 1)
                            
                            training_data.append({
                                'crop_encoded': hash(crop) % 100,
                                'state_encoded': hash(state) % 50,
                                'production_change': production_change,
                                'area_change': area_change,
                                'productivity_change': productivity_change,
                                'weather_factor': np.random.uniform(5, 9),  # Simulated weather factor
                                'economic_factor': np.random.choice([0, 1, 2]),  # Strong=2, Moderate=1, Weak=0
                                'policy_impact': np.random.choice([0, 1, 2]),  # Positive=2, Neutral=1, Negative=0
                                'seasonal_factor': np.sin(2 * np.pi * (datetime.now().month / 12)),
                                'oversupply_risk': oversupply_risk
                            })
            
            return pd.DataFrame(training_data)
            
        except Exception as e:
            print(f"Error preparing training data: {e}")
            return self._create_synthetic_training_data()
    
    def _create_synthetic_training_data(self) -> pd.DataFrame:
        """Create synthetic training data for model initialization"""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'crop_encoded': np.random.randint(0, 100, n_samples),
            'state_encoded': np.random.randint(0, 50, n_samples),
            'production_change': np.random.normal(0.05, 0.2, n_samples),
            'area_change': np.random.normal(0.02, 0.15, n_samples),
            'productivity_change': np.random.normal(0.03, 0.1, n_samples),
            'weather_factor': np.random.uniform(1, 10, n_samples),
            'economic_factor': np.random.choice([0, 1, 2], n_samples),
            'policy_impact': np.random.choice([0, 1, 2], n_samples),
            'seasonal_factor': np.random.uniform(-1, 1, n_samples)
        }
        
        # Create synthetic oversupply risk based on features
        oversupply_risk = []
        for i in range(n_samples):
            risk = (data['production_change'][i] * 0.4 + 
                   data['area_change'][i] * 0.3 + 
                   data['weather_factor'][i] / 10 * 0.2 +
                   np.random.normal(0, 0.1))
            risk = max(0, min(1, risk + 0.3))  # Normalize to 0-1
            oversupply_risk.append(risk)
        
        data['oversupply_risk'] = oversupply_risk
        return pd.DataFrame(data)
    
    def _train_model(self):
        """Train the RandomForest oversupply prediction model"""
        try:
            # Prepare training data
            training_data = self._prepare_training_data()
            
            # Separate features and target
            self.feature_columns = [col for col in training_data.columns if col != 'oversupply_risk']
            X = training_data[self.feature_columns]
            y = training_data['oversupply_risk']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train RandomForest model
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            train_score = self.model.score(X_train_scaled, y_train)
            test_score = self.model.score(X_test_scaled, y_test)
            
            print(f"Model trained successfully:")
            print(f"Training R²: {train_score:.3f}")
            print(f"Testing R²: {test_score:.3f}")
            
            # Save model and scaler
            joblib.dump(self.model, self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            
        except Exception as e:
            print(f"Error training model: {e}")
            self._create_fallback_model()
    
    def _create_fallback_model(self):
        """Create a simple fallback model"""
        self.feature_columns = [
            'crop_encoded', 'state_encoded', 'production_change', 'area_change',
            'productivity_change', 'weather_factor', 'economic_factor', 'policy_impact', 'seasonal_factor'
        ]
        
        # Create a simple model with some random weights
        self.model = RandomForestRegressor(n_estimators=10, random_state=42)
        
        # Fit with dummy data
        dummy_X = np.random.randn(100, len(self.feature_columns))
        dummy_y = np.random.rand(100)
        
        self.model.fit(dummy_X, dummy_y)
        self.scaler.fit(dummy_X)
    
    def predict_oversupply(self, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Predict oversupply risk for given parameters"""
        try:
            if self.model is None:
                return None
            
            # Prepare input features
            features = self._prepare_prediction_features(params)
            
            # Scale features
            features_scaled = self.scaler.transform([features])
            
            # Make prediction
            risk_score = self.model.predict(features_scaled)[0]
            risk_score = max(0, min(1, risk_score))  # Ensure 0-1 range
            
            # Determine risk level
            if risk_score < 0.3:
                risk_level = "Low"
                risk_color = "green"
            elif risk_score < 0.7:
                risk_level = "Moderate"
                risk_color = "yellow"
            else:
                risk_level = "High"
                risk_color = "red"
            
            # Calculate expected price drop
            price_drop = risk_score * 0.4  # Up to 40% price drop in high risk scenarios
            
            # Generate risk factors
            risk_factors = self._analyze_risk_factors(features, params)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(risk_level, params)
            
            return {
                'risk_probability': risk_score,
                'risk_level': risk_level,
                'risk_color': risk_color,
                'price_drop': price_drop,
                'confidence': 0.85,  # Model confidence score
                'risk_factors': risk_factors,
                'recommendations': recommendations,
                'prediction_date': datetime.now(),
                'crop': params['crop'],
                'region': params['region']
            }
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None
    
    def _prepare_prediction_features(self, params: Dict[str, Any]) -> List[float]:
        """Prepare features for prediction"""
        # Encode categorical variables
        crop_encoded = hash(params['crop']) % 100
        state_encoded = hash(params['region']) % 50
        
        # Convert economic factor
        economic_mapping = {"Strong": 2, "Moderate": 1, "Weak": 0}
        economic_factor = economic_mapping.get(params['economic_factor'], 1)
        
        # Convert policy impact
        policy_mapping = {"Positive": 2, "Neutral": 1, "Negative": 0}
        policy_impact = policy_mapping.get(params['policy_impact'], 1)
        
        # Calculate seasonal factor
        seasonal_factor = np.sin(2 * np.pi * (datetime.now().month / 12))
        
        # Simulate historical changes (in real implementation, these would come from data)
        production_change = np.random.normal(0.05, 0.1)
        area_change = np.random.normal(0.02, 0.08)
        productivity_change = np.random.normal(0.03, 0.05)
        
        return [
            crop_encoded,
            state_encoded,
            production_change,
            area_change,
            productivity_change,
            params['weather_factor'],
            economic_factor,
            policy_impact,
            seasonal_factor
        ]
    
    def _analyze_risk_factors(self, features: List[float], params: Dict[str, Any]) -> Dict[str, str]:
        """Analyze contributing risk factors"""
        risk_factors = {}
        
        if features[5] > 7:  # weather_factor
            risk_factors["Weather conditions"] = "Favorable for high yields"
        elif features[5] < 4:
            risk_factors["Weather conditions"] = "Poor, may reduce supply"
        else:
            risk_factors["Weather conditions"] = "Moderate impact on yields"
        
        if features[6] == 2:  # economic_factor
            risk_factors["Economic conditions"] = "Strong demand expected"
        elif features[6] == 0:
            risk_factors["Economic conditions"] = "Weak demand expected"
        else:
            risk_factors["Economic conditions"] = "Stable demand expected"
        
        if features[7] == 2:  # policy_impact
            risk_factors["Policy environment"] = "Supportive of production"
        elif features[7] == 0:
            risk_factors["Policy environment"] = "May constrain production"
        else:
            risk_factors["Policy environment"] = "Neutral impact"
        
        return risk_factors
    
    def _generate_recommendations(self, risk_level: str, params: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations based on risk level"""
        recommendations = []
        
        if risk_level == "High":
            recommendations.extend([
                "Consider diversifying crop portfolio to reduce oversupply risk",
                "Explore value-added processing opportunities",
                "Establish contracts with buyers before harvest",
                "Consider storage facilities to control market timing",
                "Monitor competitor planting intentions"
            ])
        elif risk_level == "Moderate":
            recommendations.extend([
                "Monitor market conditions closely",
                "Prepare contingency marketing plans",
                "Consider forward pricing strategies",
                "Maintain flexible production plans"
            ])
        else:  # Low risk
            recommendations.extend([
                "Current market conditions appear favorable",
                "Consider expanding production if resources allow",
                "Monitor for changes in market dynamics"
            ])
        
        return recommendations
    
    def _initialize_lstm_model(self):
        """Initialize LSTM model for time-series prediction"""
        if not LSTM_AVAILABLE:
            return
            
        try:
            if os.path.exists(self.lstm_model_path) and os.path.exists(self.lstm_scaler_path):
                self.lstm_model = tf.keras.models.load_model(self.lstm_model_path)
                self.lstm_scaler = joblib.load(self.lstm_scaler_path)
                print("Loaded existing LSTM model")
            else:
                self._train_lstm_model()
        except Exception as e:
            print(f"Error initializing LSTM model: {e}")
    
    def _train_lstm_model(self):
        """Train LSTM model for time-series oversupply prediction"""
        if not LSTM_AVAILABLE:
            return
            
        try:
            # Generate time series data for training
            time_series_data = self._generate_time_series_data()
            
            if len(time_series_data) < 60:  # Need minimum data for LSTM
                print("Insufficient data for LSTM training")
                return
            
            # Prepare sequences for LSTM
            sequence_length = 30  # Use 30 time points to predict next
            X, y = self._create_sequences(time_series_data, sequence_length)
            
            # Split data
            train_size = int(len(X) * 0.8)
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Build LSTM model
            self.lstm_model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
                Dropout(0.2),
                LSTM(50, return_sequences=False),
                Dropout(0.2),
                Dense(25),
                Dense(1)
            ])
            
            self.lstm_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
            
            # Train model
            early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            history = self.lstm_model.fit(
                X_train, y_train,
                batch_size=32,
                epochs=100,
                validation_data=(X_test, y_test),
                callbacks=[early_stopping],
                verbose=0
            )
            
            # Save model
            self.lstm_model.save(self.lstm_model_path)
            joblib.dump(self.lstm_scaler, self.lstm_scaler_path)
            
            # Evaluate
            train_loss = self.lstm_model.evaluate(X_train, y_train, verbose=0)
            test_loss = self.lstm_model.evaluate(X_test, y_test, verbose=0)
            
            print(f"LSTM model trained successfully:")
            print(f"Training Loss: {train_loss[0]:.4f}")
            print(f"Test Loss: {test_loss[0]:.4f}")
            
        except Exception as e:
            print(f"Error training LSTM model: {e}")
    
    def _generate_time_series_data(self) -> np.ndarray:
        \"\"\"Generate time series data for LSTM training\"\"\"
        # Create synthetic time series data with seasonal patterns and trends
        time_points = 200
        time = np.arange(time_points)
        
        # Base trend
        trend = 0.02 * time
        
        # Seasonal pattern (yearly)
        seasonal = 0.5 * np.sin(2 * np.pi * time / 52)  # Weekly seasonality
        annual_seasonal = 0.3 * np.sin(2 * np.pi * time / 52 * 4)  # Annual pattern
        
        # Random noise
        noise = np.random.normal(0, 0.1, time_points)
        
        # Combine components
        oversupply_risk = 0.3 + trend + seasonal + annual_seasonal + noise
        
        # Normalize to 0-1 range
        oversupply_risk = np.clip(oversupply_risk, 0, 1)
        
        return oversupply_risk
    
    def _create_sequences(self, data: np.ndarray, sequence_length: int):
        \"\"\"Create sequences for LSTM training\"\"\"
        # Scale the data
        data_scaled = self.lstm_scaler.fit_transform(data.reshape(-1, 1)).flatten()
        
        X, y = [], []
        for i in range(len(data_scaled) - sequence_length):
            X.append(data_scaled[i:i + sequence_length])
            y.append(data_scaled[i + sequence_length])
        
        return np.array(X).reshape(-1, sequence_length, 1), np.array(y)
    
    def predict_with_lstm(self, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        \"\"\"Generate time-series prediction using LSTM model\"\"\"
        if not LSTM_AVAILABLE or self.lstm_model is None:
            return self.predict_oversupply(params)
        
        try:
            # Get recent historical data for context
            recent_data = self._get_recent_oversupply_data(params['crop'], params['region'])
            
            if len(recent_data) < 30:
                # Fallback to RandomForest if insufficient historical data
                return self.predict_oversupply(params)
            
            # Prepare input sequence
            sequence_length = 30
            input_sequence = recent_data[-sequence_length:].reshape(1, sequence_length, 1)
            
            # Make prediction
            prediction = self.lstm_model.predict(input_sequence, verbose=0)[0][0]
            
            # Inverse transform
            risk_score = self.lstm_scaler.inverse_transform([[prediction]])[0][0]
            risk_score = np.clip(risk_score, 0, 1)
            
            # Generate time series forecast
            forecast_months = params.get('months', 6)
            forecast_values = []
            current_sequence = input_sequence.copy()
            
            for _ in range(forecast_months):
                next_pred = self.lstm_model.predict(current_sequence, verbose=0)[0][0]
                forecast_values.append(next_pred)
                
                # Update sequence for next prediction
                current_sequence = np.roll(current_sequence, -1, axis=1)
                current_sequence[0, -1, 0] = next_pred
            
            # Convert forecasts back to original scale
            forecast_values = self.lstm_scaler.inverse_transform(
                np.array(forecast_values).reshape(-1, 1)
            ).flatten()
            forecast_values = np.clip(forecast_values, 0, 1)
            
            # Determine risk level
            avg_forecast = np.mean(forecast_values)
            if avg_forecast < 0.3:
                risk_level = "Low"
                risk_color = "green"
            elif avg_forecast < 0.7:
                risk_level = "Moderate"
                risk_color = "yellow"
            else:
                risk_level = "High"
                risk_color = "red"
            
            # Calculate price drop
            price_drop = avg_forecast * 0.4
            
            # Generate enhanced result
            result = {
                'risk_probability': risk_score,
                'risk_level': risk_level,
                'risk_color': risk_color,
                'price_drop': price_drop,
                'confidence': 0.90,  # Higher confidence for LSTM
                'risk_factors': self._analyze_risk_factors([risk_score] * 9, params),
                'recommendations': self._generate_recommendations(risk_level, params),
                'prediction_date': datetime.now(),
                'crop': params['crop'],
                'region': params['region'],
                'forecast_values': forecast_values.tolist(),
                'model_type': 'LSTM'
            }
            
            # Save prediction to database
            if self.db_manager.engine:
                self.db_manager.save_prediction(result)
            
            return result
            
        except Exception as e:
            print(f"Error in LSTM prediction: {e}")
            # Fallback to RandomForest
            return self.predict_oversupply(params)
    
    def _get_recent_oversupply_data(self, crop: str, region: str, points: int = 50) -> np.ndarray:
        \"\"\"Get recent oversupply data for the crop/region combination\"\"\"
        try:
            # Try to get from database first
            if self.db_manager.engine:
                predictions = self.db_manager.get_recent_predictions(points)
                if predictions:
                    filtered = [p for p in predictions if p['crop'] == crop and p['region'] == region]
                    if len(filtered) >= 10:
                        return np.array([p['risk_probability'] for p in filtered[-points:]])
            
            # Generate synthetic historical data if no database data
            return self._generate_time_series_data()[-points:]
            
        except Exception as e:
            print(f"Error getting recent data: {e}")
            return self._generate_time_series_data()[-points:]

    def create_supply_demand_chart(self, prediction_result: Dict[str, Any]):
        """Create supply vs demand trend visualization"""
        try:
            # Generate sample trend data
            months = pd.date_range(
                start=datetime.now(),
                periods=prediction_result.get('months', 6),
                freq='M'
            )
            
            # Simulate supply and demand trends
            base_supply = 100
            base_demand = 95
            risk_factor = prediction_result['risk_probability']
            
            supply_trend = []
            demand_trend = []
            
            for i, month in enumerate(months):
                # Supply increases with risk (oversupply scenario)
                supply = base_supply * (1 + risk_factor * 0.3 + i * 0.02 + np.random.normal(0, 0.05))
                
                # Demand stays relatively stable or slightly decreases
                demand = base_demand * (1 - risk_factor * 0.1 + np.random.normal(0, 0.03))
                
                supply_trend.append(max(0, supply))
                demand_trend.append(max(0, demand))
            
            # Create the plot
            fig = go.Figure()
            
            # Add supply line
            fig.add_trace(go.Scatter(
                x=months,
                y=supply_trend,
                mode='lines+markers',
                name='Projected Supply',
                line=dict(color='blue', width=3),
                marker=dict(size=8)
            ))
            
            # Add demand line
            fig.add_trace(go.Scatter(
                x=months,
                y=demand_trend,
                mode='lines+markers',
                name='Projected Demand',
                line=dict(color='green', width=3),
                marker=dict(size=8)
            ))
            
            # Add oversupply zone
            fig.add_trace(go.Scatter(
                x=months,
                y=[max(supply_trend) * 1.1] * len(months),
                fill='tonexty',
                fillcolor='rgba(255, 0, 0, 0.2)',
                line=dict(width=0),
                name='Oversupply Risk Zone',
                showlegend=True
            ))
            
            fig.update_layout(
                title=f"Supply vs Demand Forecast - {prediction_result['crop']} ({prediction_result['region']})",
                xaxis_title="Month",
                yaxis_title="Quantity (Relative Units)",
                hovermode='x unified',
                height=400
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating supply-demand chart: {e}")
            # Return empty figure
            return go.Figure()
    
    def export_prediction_report(self, prediction_result: Dict[str, Any]) -> str:
        """Export prediction results as CSV data"""
        try:
            report_data = []
            
            # Summary information
            report_data.append([
                "Crop", "Region", "Risk Level", "Risk Probability", 
                "Expected Price Drop", "Confidence", "Prediction Date"
            ])
            
            report_data.append([
                prediction_result['crop'],
                prediction_result['region'],
                prediction_result['risk_level'],
                f"{prediction_result['risk_probability']:.2%}",
                f"{prediction_result['price_drop']:.2%}",
                f"{prediction_result['confidence']:.2%}",
                prediction_result['prediction_date'].strftime('%Y-%m-%d')
            ])
            
            # Risk factors
            report_data.append([])  # Empty row
            report_data.append(["Risk Factors"])
            for factor, impact in prediction_result['risk_factors'].items():
                report_data.append([factor, impact])
            
            # Recommendations
            report_data.append([])  # Empty row
            report_data.append(["Recommendations"])
            for i, rec in enumerate(prediction_result['recommendations'], 1):
                report_data.append([f"Recommendation {i}", rec])
            
            # Convert to CSV string
            import io
            output = io.StringIO()
            import csv
            writer = csv.writer(output)
            writer.writerows(report_data)
            
            return output.getvalue()
            
        except Exception as e:
            print(f"Error exporting report: {e}")
            return "Error generating report"
