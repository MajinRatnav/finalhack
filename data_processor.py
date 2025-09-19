import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from typing import Dict, List, Any, Optional

class DataProcessor:
    """Data processing utilities for agricultural market data"""
    
    def __init__(self):
        self.processed_data_cache = {}
    
    def process_market_data(self, historical_data: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """Process historical market data for analysis"""
        try:
            if historical_data.empty:
                return None
            
            # Ensure date column is datetime
            if 'date' in historical_data.columns:
                historical_data['date'] = pd.to_datetime(historical_data['date'])
                historical_data = historical_data.sort_values('date')
            
            # Calculate price changes and moving averages
            historical_data['price_change'] = historical_data['price'].pct_change()
            historical_data['price_ma_7'] = historical_data['price'].rolling(window=7).mean()
            historical_data['price_ma_30'] = historical_data['price'].rolling(window=30).mean()
            
            # Calculate volatility
            historical_data['volatility'] = historical_data['price_change'].rolling(window=30).std()
            
            # Seasonal analysis
            historical_data['month'] = historical_data['date'].dt.month
            historical_data['quarter'] = historical_data['date'].dt.quarter
            
            seasonal_patterns = historical_data.groupby('month')['price'].agg([
                'mean', 'std', 'count'
            ]).to_dict(orient='index')
            
            # Trend analysis
            recent_30_days = historical_data.tail(30)
            trend_slope = np.polyfit(range(len(recent_30_days)), recent_30_days['price'], 1)[0]
            
            processed_data = {
                'raw_data': historical_data,
                'seasonal_patterns': seasonal_patterns,
                'trend_slope': trend_slope,
                'current_price': historical_data['price'].iloc[-1] if not historical_data.empty else 0,
                'price_volatility': historical_data['volatility'].mean(),
                'volume_trend': historical_data['volume'].tail(30).mean() if 'volume' in historical_data.columns else 0
            }
            
            return processed_data
            
        except Exception as e:
            print(f"Error processing market data: {e}")
            return None
    
    def compare_crops(self, crops: List[str], metric: str) -> Optional[Dict[str, Any]]:
        """Compare multiple crops based on specified metric"""
        try:
            comparison_data = {
                'crops': crops,
                'metric': metric,
                'data': {}
            }
            
            for crop in crops:
                # Generate comparison data based on metric
                if metric == "Price Trends":
                    # Simulate price trend data
                    dates = pd.date_range(start='2023-01-01', end='2024-09-19', freq='D')
                    base_price = np.random.uniform(50, 200)
                    trend = np.random.uniform(-0.1, 0.1)
                    noise = np.random.normal(0, 5, len(dates))
                    prices = base_price + trend * np.arange(len(dates)) + noise
                    
                    comparison_data['data'][crop] = {
                        'dates': dates.tolist(),
                        'values': prices.tolist(),
                        'current_value': prices[-1],
                        'change_percent': ((prices[-1] - prices[0]) / prices[0]) * 100
                    }
                
                elif metric == "Production Volume":
                    # Simulate production volume data
                    months = pd.date_range(start='2023-01-01', end='2024-09-19', freq='M')
                    base_volume = np.random.uniform(1000, 10000)
                    seasonal_factor = np.sin(2 * np.pi * np.arange(len(months)) / 12) * 0.3 + 1
                    volumes = base_volume * seasonal_factor + np.random.normal(0, base_volume * 0.1, len(months))
                    
                    comparison_data['data'][crop] = {
                        'dates': months.tolist(),
                        'values': volumes.tolist(),
                        'current_value': volumes[-1],
                        'total_production': volumes.sum()
                    }
                
                elif metric == "Market Volatility":
                    # Calculate volatility metrics
                    volatility_data = np.random.uniform(0.1, 0.5, 12)  # Monthly volatility
                    comparison_data['data'][crop] = {
                        'monthly_volatility': volatility_data.tolist(),
                        'avg_volatility': volatility_data.mean(),
                        'max_volatility': volatility_data.max()
                    }
                
                elif metric == "Demand Forecast":
                    # Generate demand forecast data
                    future_weeks = 12
                    current_demand = np.random.uniform(5000, 20000)
                    growth_rate = np.random.uniform(-0.02, 0.05)
                    forecasted_demand = [current_demand * (1 + growth_rate) ** i for i in range(future_weeks)]
                    
                    comparison_data['data'][crop] = {
                        'forecast_weeks': list(range(1, future_weeks + 1)),
                        'forecasted_demand': forecasted_demand,
                        'growth_rate': growth_rate,
                        'peak_demand': max(forecasted_demand)
                    }
            
            return comparison_data
            
        except Exception as e:
            print(f"Error comparing crops: {e}")
            return None
    
    def process_weather_data(self, weather_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process weather data for crop analysis"""
        try:
            # Calculate weather indices
            temp_stress_index = max(0, abs(weather_data.get('temperature', 70) - 70) / 30)
            rainfall_adequacy = min(1, weather_data.get('rainfall', 0) / 2.0)  # Optimal ~2 inches
            humidity_index = 1 - abs(weather_data.get('humidity', 60) - 60) / 60
            
            # Overall weather favorability score
            weather_score = (1 - temp_stress_index) * 0.4 + rainfall_adequacy * 0.4 + humidity_index * 0.2
            
            processed_weather = {
                'temperature_stress': temp_stress_index,
                'rainfall_adequacy': rainfall_adequacy,
                'humidity_index': humidity_index,
                'overall_favorability': weather_score,
                'impact_on_yield': weather_score * 0.3  # Weather can impact yield by up to 30%
            }
            
            return processed_weather
            
        except Exception as e:
            print(f"Error processing weather data: {e}")
            return None
    
    def calculate_demand_indicators(self, market_data: pd.DataFrame, economic_factors: Dict[str, float] = None) -> Dict[str, float]:
        """Calculate demand indicators from market data"""
        try:
            indicators = {}
            
            if not market_data.empty and 'price' in market_data.columns and 'volume' in market_data.columns:
                # Price-volume correlation  
                if len(market_data['price'].dropna()) > 1 and len(market_data['volume'].dropna()) > 1:
                    indicators['price_volume_correlation'] = market_data['price'].corr(market_data['volume'])
                else:
                    indicators['price_volume_correlation'] = 0.0
                
                # Demand elasticity (simplified)
                price_change = market_data['price'].pct_change().dropna()
                volume_change = market_data['volume'].pct_change().dropna()
                
                if len(price_change) > 1 and len(volume_change) > 1:
                    elasticity = (volume_change.mean() / price_change.mean()) if price_change.mean() != 0 else 0
                    indicators['demand_elasticity'] = elasticity
                
                # Market momentum
                indicators['price_momentum'] = market_data['price'].tail(10).mean() / market_data['price'].head(10).mean()
                
            # Economic factor adjustments
            if economic_factors:
                indicators['economic_adjustment'] = sum(economic_factors.values()) / len(economic_factors)
            
            return indicators
            
        except Exception as e:
            print(f"Error calculating demand indicators: {e}")
            return {}
    
    def normalize_data(self, data: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Normalize specified columns for ML processing"""
        try:
            normalized_data = data.copy()
            
            for column in columns:
                if column in data.columns:
                    col_min = data[column].min()
                    col_max = data[column].max()
                    if col_max > col_min:
                        normalized_data[column] = (data[column] - col_min) / (col_max - col_min)
            
            return normalized_data
            
        except Exception as e:
            print(f"Error normalizing data: {e}")
            return data
