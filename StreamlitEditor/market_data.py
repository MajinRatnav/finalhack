import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import json
import os

class MarketDataManager:
    """Manages market data storage and retrieval"""
    
    def __init__(self, apy_loader):
        self.apy_loader = apy_loader
        self.data_storage = {
            'market_data': [],
            'weather_data': [],
            'consumer_trends': []
        }
        
        # Create data directory
        os.makedirs("data", exist_ok=True)
        
        # Load existing data
        self._load_market_data()
    
    def _load_market_data(self):
        """Load existing market data from file"""
        try:
            market_file = "data/market_data.json"
            if os.path.exists(market_file):
                with open(market_file, 'r') as f:
                    self.data_storage = json.load(f)
            else:
                # Initialize with sample data
                self._initialize_sample_data()
                
        except Exception as e:
            print(f"Error loading market data: {e}")
            self._initialize_sample_data()
    
    def _save_market_data(self):
        """Save market data to file"""
        try:
            market_file = "data/market_data.json"
            with open(market_file, 'w') as f:
                json.dump(self.data_storage, f, default=str, indent=2)
                
        except Exception as e:
            print(f"Error saving market data: {e}")
    
    def _initialize_sample_data(self):
        """Initialize with sample market data"""
        # Sample market price data
        self.data_storage['market_data'] = [
            {
                'crop': 'Rice',
                'price': 425.0,
                'volume': 50000,
                'market': 'Chicago',
                'date': (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
                'quality': 'Premium'
            },
            {
                'crop': 'Wheat',
                'price': 380.0,
                'volume': 75000,
                'market': 'Kansas City',
                'date': (datetime.now() - timedelta(days=2)).strftime('%Y-%m-%d'),
                'quality': 'Standard'
            }
        ]
        
        # Sample weather data
        self.data_storage['weather_data'] = [
            {
                'region': 'Midwest',
                'temperature': 72.0,
                'rainfall': 1.2,
                'humidity': 65,
                'date': (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
                'conditions': 'Partly Cloudy'
            }
        ]
        
        # Sample consumer trends
        self.data_storage['consumer_trends'] = [
            {
                'type': 'Demand Increase',
                'crop': 'Rice',
                'impact': 7,
                'description': 'Increased demand due to seasonal factors',
                'date': datetime.now().strftime('%Y-%m-%d')
            }
        ]
    
    def get_historical_data(self, crop: str, start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
        """Get historical market data for a crop within date range"""
        try:
            # Filter market data for the specified crop and date range
            filtered_data = []
            
            for entry in self.data_storage['market_data']:
                if entry['crop'] == crop:
                    entry_date = datetime.strptime(entry['date'], '%Y-%m-%d')
                    if start_date <= entry_date <= end_date:
                        filtered_data.append(entry)
            
            if not filtered_data:
                # Generate synthetic historical data if no real data exists
                return self._generate_synthetic_historical_data(crop, start_date, end_date)
            
            return pd.DataFrame(filtered_data)
            
        except Exception as e:
            print(f"Error getting historical data: {e}")
            return None
    
    def _generate_synthetic_historical_data(self, crop: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Generate synthetic historical data for demonstration"""
        try:
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            
            # Base price varies by crop type
            base_prices = {
                'Rice': 400, 'Wheat': 350, 'Corn': 300, 'Barley': 280,
                'Cotton': 500, 'Soybean': 450, 'Sugarcane': 150
            }
            base_price = base_prices.get(crop, 350)
            
            data = []
            for date in date_range:
                # Add seasonal and random variations
                seasonal_factor = 1 + 0.1 * np.sin(2 * np.pi * (date.dayofyear / 365))
                random_factor = 1 + np.random.normal(0, 0.05)
                
                price = base_price * seasonal_factor * random_factor
                volume = np.random.randint(10000, 100000)
                
                data.append({
                    'crop': crop,
                    'date': date.strftime('%Y-%m-%d'),
                    'price': round(price, 2),
                    'volume': volume,
                    'market': 'Sample Market',
                    'quality': np.random.choice(['Premium', 'Standard', 'Lower'])
                })
            
            return pd.DataFrame(data)
            
        except Exception as e:
            print(f"Error generating synthetic data: {e}")
            return pd.DataFrame()
    
    def get_recent_updates(self) -> List[Dict[str, Any]]:
        """Get recent market updates"""
        try:
            recent_updates = []
            
            # Get recent entries from market data
            for entry in self.data_storage['market_data'][-5:]:  # Last 5 entries
                entry_date = datetime.strptime(entry['date'], '%Y-%m-%d')
                days_old = (datetime.now() - entry_date).days
                
                if days_old <= 7:  # Within last week
                    update = {
                        'crop': entry['crop'],
                        'date': entry['date'],
                        'summary': f"Price: ${entry['price']}/ton, Volume: {entry['volume']} units",
                        'price_change': f"+${np.random.uniform(-20, 30):.2f}"  # Simulated change
                    }
                    recent_updates.append(update)
            
            return recent_updates
            
        except Exception as e:
            print(f"Error getting recent updates: {e}")
            return []
    
    def add_market_data(self, market_entry: Dict[str, Any]) -> bool:
        """Add new market data entry"""
        try:
            # Convert date to string format
            if isinstance(market_entry['date'], datetime):
                market_entry['date'] = market_entry['date'].strftime('%Y-%m-%d')
            
            self.data_storage['market_data'].append(market_entry)
            self._save_market_data()
            return True
            
        except Exception as e:
            print(f"Error adding market data: {e}")
            return False
    
    def add_weather_data(self, weather_entry: Dict[str, Any]) -> bool:
        """Add new weather data entry"""
        try:
            # Convert date to string format
            if isinstance(weather_entry['date'], datetime):
                weather_entry['date'] = weather_entry['date'].strftime('%Y-%m-%d')
            
            self.data_storage['weather_data'].append(weather_entry)
            self._save_market_data()
            return True
            
        except Exception as e:
            print(f"Error adding weather data: {e}")
            return False
    
    def add_consumer_trend(self, trend_entry: Dict[str, Any]) -> bool:
        """Add new consumer trend entry"""
        try:
            # Convert date to string format
            if isinstance(trend_entry['date'], datetime):
                trend_entry['date'] = trend_entry['date'].strftime('%Y-%m-%d')
            
            self.data_storage['consumer_trends'].append(trend_entry)
            self._save_market_data()
            return True
            
        except Exception as e:
            print(f"Error adding consumer trend: {e}")
            return False