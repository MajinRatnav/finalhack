import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Any, Optional
import json

class CropForecaster:
    """ML-based crop demand forecasting system"""
    
    def __init__(self, apy_loader):
        self.apy_loader = apy_loader
        self.models = {}
        self.scalers = {}
        self.feature_columns = [
            'price_lag1', 'price_lag7', 'volume_lag1', 'seasonal_factor',
            'weather_score', 'economic_indicator', 'supply_disruption'
        ]
    
    def generate_forecast(self, forecast_params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Generate demand forecast using ML models"""
        try:
            crop = forecast_params['crop']
            weeks = forecast_params['weeks']
            
            # Prepare training data
            training_data = self._prepare_training_data(crop, forecast_params)
            
            if training_data is None or len(training_data) < 10:
                return self._generate_fallback_forecast(forecast_params)
            
            # Train or update model
            model = self._train_forecast_model(crop, training_data)
            
            if model is None:
                return self._generate_fallback_forecast(forecast_params)
            
            # Generate forecast
            forecast_data = self._predict_demand(model, crop, weeks, forecast_params)
            
            # Calculate forecast metrics
            forecast_result = self._calculate_forecast_metrics(forecast_data, forecast_params)
            
            return forecast_result
            
        except Exception as e:
            print(f"Error generating forecast: {e}")
            return self._generate_fallback_forecast(forecast_params)
    
    def _prepare_training_data(self, crop: str, forecast_params: Dict[str, Any]) -> Optional[pd.DataFrame]:
        """Prepare training data for the ML model"""
        try:
            # Generate synthetic historical data based on crop characteristics
            crop_data = self.apy_loader.get_crop_data(crop)
            
            if not crop_data:
                return None
            
            # Create time series data (last 2 years)
            end_date = datetime.now()
            start_date = end_date - timedelta(days=730)
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            
            # Base parameters from crop characteristics
            base_demand = crop_data.get('avg_production', 10000)
            seasonality_factor = crop_data.get('seasonality_strength', 0.3)
            price_sensitivity = crop_data.get('price_elasticity', -0.5)
            
            training_data = []
            
            for i, date in enumerate(date_range):
                # Seasonal component
                day_of_year = date.timetuple().tm_yday
                seasonal_factor = 1 + seasonality_factor * np.sin(2 * np.pi * day_of_year / 365)
                
                # Trend component
                trend_factor = 1 + 0.001 * i  # Small positive trend
                
                # Price factors (simulated)
                base_price = 100 + 20 * np.sin(2 * np.pi * i / 365) + np.random.normal(0, 5)
                price_lag1 = base_price * (1 + np.random.normal(0, 0.02))
                price_lag7 = base_price * (1 + np.random.normal(0, 0.05))
                
                # Volume factors
                volume_lag1 = base_demand * seasonal_factor * (1 + np.random.normal(0, 0.1))
                
                # Weather score (0-1, higher is better)
                weather_score = 0.7 + 0.2 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 0.1)
                weather_score = np.clip(weather_score, 0, 1)
                
                # Economic indicator
                economic_indicator = 1 + 0.02 * np.sin(2 * np.pi * i / 1000) + np.random.normal(0, 0.01)
                
                # Supply disruption risk
                supply_disruption = forecast_params.get('supply_disruption', 0.2)
                supply_disruption += np.random.normal(0, 0.05)
                supply_disruption = np.clip(supply_disruption, 0, 1)
                
                # Target demand
                demand = (base_demand * seasonal_factor * trend_factor * 
                         (1 + price_sensitivity * (price_lag1 - 100) / 100) *
                         weather_score * economic_indicator * 
                         (1 - supply_disruption * 0.3))
                
                training_data.append({
                    'date': date,
                    'demand': max(demand, base_demand * 0.1),  # Minimum demand
                    'price_lag1': price_lag1,
                    'price_lag7': price_lag7,
                    'volume_lag1': volume_lag1,
                    'seasonal_factor': seasonal_factor,
                    'weather_score': weather_score,
                    'economic_indicator': economic_indicator,
                    'supply_disruption': supply_disruption
                })
            
            df = pd.DataFrame(training_data)
            return df
            
        except Exception as e:
            print(f"Error preparing training data: {e}")
            return None
    
    def _train_forecast_model(self, crop: str, training_data: pd.DataFrame) -> Optional[object]:
        """Train or update the forecasting model for a specific crop"""
        try:
            # Prepare features and target
            X = training_data[self.feature_columns].fillna(0)
            y = training_data['demand']
            
            # Scale features
            if crop not in self.scalers:
                self.scalers[crop] = StandardScaler()
            
            X_scaled = self.scalers[crop].fit_transform(X)
            
            # Train ensemble model (Random Forest + Linear Regression)
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            lr_model = LinearRegression()
            
            rf_model.fit(X_scaled, y)
            lr_model.fit(X_scaled, y)
            
            # Store both models
            self.models[crop] = {
                'rf': rf_model,
                'lr': lr_model,
                'last_trained': datetime.now(),
                'feature_importance': dict(zip(self.feature_columns, rf_model.feature_importances_))
            }
            
            return self.models[crop]
            
        except Exception as e:
            print(f"Error training forecast model: {e}")
            return None
    
    def _predict_demand(self, model: Dict[str, Any], crop: str, weeks: int, forecast_params: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate demand predictions for specified weeks"""
        try:
            forecast_data = []
            
            # Get crop data for base parameters
            crop_data = self.apy_loader.get_crop_data(crop)
            base_demand = crop_data.get('avg_production', 10000) if crop_data else 10000
            
            # Starting values (last known values)
            last_price = 100
            last_volume = base_demand
            
            for week in range(1, weeks + 1):
                future_date = datetime.now() + timedelta(weeks=week)
                
                # Seasonal factor
                day_of_year = future_date.timetuple().tm_yday
                seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * day_of_year / 365)
                
                # Apply user parameters
                seasonal_factor *= forecast_params.get('seasonal_weight', 0.7)
                
                # Market sentiment adjustment
                sentiment_adj = {'Bullish': 1.1, 'Neutral': 1.0, 'Bearish': 0.9}
                sentiment_factor = sentiment_adj.get(forecast_params.get('market_sentiment', 'Neutral'), 1.0)
                
                # Weather score
                weather_score = 0.8 if forecast_params.get('include_weather', True) else 0.7
                
                # Economic indicator
                economic_indicator = 1.02 if forecast_params.get('include_economic', True) else 1.0
                
                # Supply disruption
                supply_disruption = forecast_params.get('supply_disruption', 0.2)
                
                # Prepare features for prediction
                features = [
                    last_price * (1 + np.random.normal(0, 0.01)),  # price_lag1
                    last_price * (1 + np.random.normal(0, 0.03)),  # price_lag7
                    last_volume * (1 + np.random.normal(0, 0.02)), # volume_lag1
                    seasonal_factor,
                    weather_score,
                    economic_indicator,
                    supply_disruption
                ]
                
                # Scale features
                features_scaled = self.scalers[crop].transform([features])
                
                # Get predictions from both models
                rf_pred = model['rf'].predict(features_scaled)[0]
                lr_pred = model['lr'].predict(features_scaled)[0]
                
                # Ensemble prediction (weighted average)
                ensemble_pred = 0.7 * rf_pred + 0.3 * lr_pred
                
                # Apply sentiment factor
                final_demand = ensemble_pred * sentiment_factor
                
                # Add some realistic noise
                final_demand *= (1 + np.random.normal(0, 0.05))
                final_demand = max(final_demand, base_demand * 0.2)  # Minimum demand
                
                forecast_data.append({
                    'week': week,
                    'date': future_date,
                    'predicted_demand': final_demand,
                    'confidence': self._calculate_prediction_confidence(week, features),
                    'seasonal_factor': seasonal_factor,
                    'sentiment_factor': sentiment_factor
                })
                
                # Update last values for next iteration
                last_volume = final_demand
            
            return forecast_data
            
        except Exception as e:
            print(f"Error predicting demand: {e}")
            return []
    
    def _calculate_prediction_confidence(self, week: int, features: List[float]) -> float:
        """Calculate confidence score for prediction"""
        try:
            # Base confidence decreases with forecast horizon
            base_confidence = max(0.5, 0.95 - 0.05 * week)
            
            # Adjust based on feature stability
            feature_stability = 1.0 - np.std(features) / np.mean(np.abs(features)) if np.mean(np.abs(features)) > 0 else 0.5
            feature_stability = np.clip(feature_stability, 0, 1)
            
            # Final confidence
            confidence = base_confidence * (0.7 + 0.3 * feature_stability)
            return np.clip(confidence, 0.3, 0.95)
            
        except Exception:
            return 0.7
    
    def _calculate_forecast_metrics(self, forecast_data: List[Dict[str, Any]], forecast_params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate summary metrics for the forecast"""
        try:
            if not forecast_data:
                return None
            
            demands = [item['predicted_demand'] for item in forecast_data]
            confidences = [item['confidence'] for item in forecast_data]
            
            # Find peak demand week
            peak_demand_idx = np.argmax(demands)
            peak_week = forecast_data[peak_demand_idx]['week']
            
            # Calculate average change from current baseline
            baseline_demand = demands[0] if demands else 10000
            changes = [(demand - baseline_demand) / baseline_demand * 100 for demand in demands]
            avg_change = np.mean(changes)
            
            # Overall confidence
            overall_confidence = np.mean(confidences)
            
            # Key factors influencing forecast
            key_factors = []
            if forecast_params.get('include_weather'):
                key_factors.append('Weather Patterns')
            if forecast_params.get('include_economic'):
                key_factors.append('Economic Indicators')
            if forecast_params.get('seasonal_weight', 0) > 0.5:
                key_factors.append('Seasonal Trends')
            if forecast_params.get('supply_disruption', 0) > 0.3:
                key_factors.append('Supply Chain Risk')
            
            forecast_result = {
                'crop': forecast_params['crop'],
                'forecast_horizon': forecast_params['weeks'],
                'forecast_data': forecast_data,
                'peak_week': peak_week,
                'peak_demand': demands[peak_demand_idx],
                'avg_change': avg_change,
                'confidence': overall_confidence,
                'total_forecasted_demand': sum(demands),
                'key_factors': key_factors,
                'model_used': 'Ensemble (RF + LR)',
                'generated_at': datetime.now()
            }
            
            return forecast_result
            
        except Exception as e:
            print(f"Error calculating forecast metrics: {e}")
            return None
    
    def _generate_fallback_forecast(self, forecast_params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a simple forecast when ML models fail"""
        try:
            crop = forecast_params['crop']
            weeks = forecast_params['weeks']
            
            # Get base demand from crop data
            crop_data = self.apy_loader.get_crop_data(crop)
            base_demand = crop_data.get('avg_production', 10000) if crop_data else 10000
            
            # Simple trend-based forecast
            forecast_data = []
            growth_rate = 0.02  # 2% weekly growth
            
            # Apply market sentiment
            sentiment_multiplier = {'Bullish': 1.05, 'Neutral': 1.0, 'Bearish': 0.95}
            sentiment = forecast_params.get('market_sentiment', 'Neutral')
            growth_rate *= sentiment_multiplier.get(sentiment, 1.0)
            
            for week in range(1, weeks + 1):
                # Simple exponential growth with seasonal variation
                seasonal_adj = 1 + 0.1 * np.sin(2 * np.pi * week / 52)  # Annual seasonality
                demand = base_demand * (1 + growth_rate) ** week * seasonal_adj
                
                # Add some noise
                demand *= (1 + np.random.normal(0, 0.03))
                demand = max(demand, base_demand * 0.5)
                
                forecast_data.append({
                    'week': week,
                    'date': datetime.now() + timedelta(weeks=week),
                    'predicted_demand': demand,
                    'confidence': max(0.4, 0.8 - 0.02 * week),  # Decreasing confidence
                    'seasonal_factor': seasonal_adj,
                    'sentiment_factor': sentiment_multiplier.get(sentiment, 1.0)
                })
            
            # Calculate metrics
            demands = [item['predicted_demand'] for item in forecast_data]
            peak_week = np.argmax(demands) + 1
            avg_change = ((demands[-1] - demands[0]) / demands[0]) * 100 if demands[0] > 0 else 0
            
            return {
                'crop': crop,
                'forecast_horizon': weeks,
                'forecast_data': forecast_data,
                'peak_week': peak_week,
                'peak_demand': max(demands),
                'avg_change': avg_change,
                'confidence': 0.6,  # Lower confidence for fallback
                'total_forecasted_demand': sum(demands),
                'key_factors': ['Historical Trends', 'Market Sentiment'],
                'model_used': 'Simple Trend Model (Fallback)',
                'generated_at': datetime.now()
            }
            
        except Exception as e:
            print(f"Error in fallback forecast: {e}")
            return None
