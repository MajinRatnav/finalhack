import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

class DataProcessor:
    """Data processing utilities for agricultural data"""
    
    def __init__(self):
        self.processed_cache = {}
    
    def process_market_data(self, raw_data: pd.DataFrame) -> pd.DataFrame:
        """Process raw market data for analysis"""
        try:
            if raw_data is None or raw_data.empty:
                return pd.DataFrame()
            
            processed_data = raw_data.copy()
            
            # Add date-based features
            if 'date' in processed_data.columns:
                processed_data['year'] = pd.to_datetime(processed_data['date']).dt.year
                processed_data['month'] = pd.to_datetime(processed_data['date']).dt.month
                processed_data['day_of_year'] = pd.to_datetime(processed_data['date']).dt.dayofyear
            
            # Calculate moving averages if price data exists
            if 'price' in processed_data.columns:
                processed_data['price_ma_7'] = processed_data['price'].rolling(window=7).mean()
                processed_data['price_ma_30'] = processed_data['price'].rolling(window=30).mean()
                processed_data['price_volatility'] = processed_data['price'].rolling(window=30).std()
            
            return processed_data
            
        except Exception as e:
            print(f"Error processing market data: {e}")
            return pd.DataFrame()
    
    def generate_crop_comparison(self, crops: List[str], period: str, metric: str) -> Optional[List[Dict[str, Any]]]:
        """Generate comparison data for multiple crops"""
        try:
            comparison_data = []
            
            for crop in crops:
                # Generate sample data for comparison
                data_point = {
                    'crop': crop,
                    'price_trend': np.random.uniform(0.8, 1.2),
                    'production_volume': np.random.uniform(1000, 5000),
                    'market_demand': np.random.uniform(0.7, 1.3),
                    'volatility': np.random.uniform(0.1, 0.4),
                    'seasonal_factor': np.sin(2 * np.pi * (datetime.now().month / 12))
                }
                comparison_data.append(data_point)
            
            return comparison_data
            
        except Exception as e:
            print(f"Error generating crop comparison: {e}")
            return None