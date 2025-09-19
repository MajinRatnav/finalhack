import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import os

class MarketDataManager:
    """Market data management with persistence"""
    
    def __init__(self, apy_loader):
        self.apy_loader = apy_loader
        self.data_dir = "data"
        self.market_data_file = os.path.join(self.data_dir, "market_data.json")
        self.weather_data_file = os.path.join(self.data_dir, "weather_data.json")
        
        # Ensure data directory exists
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        
        # Initialize data files if they don't exist
        self._initialize_data_files()
    
    def _initialize_data_files(self):
        """Initialize data files with default structure"""
        try:
            if not os.path.exists(self.market_data_file):
                initial_market_data = {
                    "market_prices": [],
                    "consumer_trends": [],
                    "last_updated": datetime.now().isoformat()
                }
                with open(self.market_data_file, 'w') as f:
                    json.dump(initial_market_data, f, indent=2)
            
            if not os.path.exists(self.weather_data_file):
                initial_weather_data = {
                    "weather_records": [],
                    "last_updated": datetime.now().isoformat()
                }
                with open(self.weather_data_file, 'w') as f:
                    json.dump(initial_weather_data, f, indent=2)
                    
        except Exception as e:
            print(f"Error initializing data files: {e}")
    
    def get_historical_data(self, crop_type: str, start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
        """Get historical market data for a specific crop and date range"""
        try:
            # Load existing market data
            market_data = self._load_market_data()
            
            # Filter for the specific crop and date range
            historical_records = []
            
            for record in market_data.get("market_prices", []):
                if record.get("crop") == crop_type:
                    record_date = datetime.fromisoformat(record.get("date", ""))
                    if start_date <= record_date <= end_date:
                        historical_records.append(record)
            
            # If we have some data, return it
            if historical_records:
                df = pd.DataFrame(historical_records)
                df['date'] = pd.to_datetime(df['date'])
                return df.sort_values('date')
            
            # Generate synthetic historical data if no real data exists
            return self._generate_synthetic_historical_data(crop_type, start_date, end_date)
            
        except Exception as e:
            print(f"Error getting historical data: {e}")
            return None
    
    def _generate_synthetic_historical_data(self, crop_type: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Generate realistic synthetic historical data"""
        try:
            # Get crop characteristics from APY data
            crop_data = self.apy_loader.get_crop_data(crop_type)
            
            # Base parameters
            base_price = crop_data.get('avg_price', 100) if crop_data else np.random.uniform(50, 200)
            base_volume = crop_data.get('avg_production', 10000) if crop_data else np.random.uniform(5000, 50000)
            
            # Generate date range
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            
            historical_data = []
            
            for i, date in enumerate(date_range):
                # Seasonal price variation
                day_of_year = date.timetuple().tm_yday
                seasonal_factor = 1 + 0.2 * np.sin(2 * np.pi * day_of_year / 365)
                
                # Long-term trend
                trend_factor = 1 + 0.0005 * i  # Small positive trend
                
                # Random variations
                price_noise = np.random.normal(0, 0.05)  # 5% daily volatility
                volume_noise = np.random.normal(0, 0.1)   # 10% volume volatility
                
                # Calculate price and volume
                price = base_price * seasonal_factor * trend_factor * (1 + price_noise)
                volume = base_volume * seasonal_factor * (1 + volume_noise)
                
                # Ensure positive values
                price = max(price, base_price * 0.5)
                volume = max(volume, base_volume * 0.1)
                
                historical_data.append({
                    'date': date,
                    'crop': crop_type,
                    'price': price,
                    'volume': volume,
                    'market': np.random.choice(['Chicago', 'New York', 'Kansas City']),
                    'quality': np.random.choice(['Premium', 'Standard', 'Lower'], p=[0.2, 0.6, 0.2])
                })
            
            return pd.DataFrame(historical_data)
            
        except Exception as e:
            print(f"Error generating synthetic data: {e}")
            return pd.DataFrame()
    
    def add_market_data(self, market_entry: Dict[str, Any]) -> bool:
        """Add new market data entry"""
        try:
            # Load existing data
            market_data = self._load_market_data()
            
            # Prepare new entry
            new_entry = {
                'crop': market_entry.get('crop'),
                'price': float(market_entry.get('price', 0)),
                'volume': int(market_entry.get('volume', 0)),
                'market': market_entry.get('market'),
                'date': market_entry.get('date').isoformat() if market_entry.get('date') and hasattr(market_entry.get('date'), 'isoformat') else str(market_entry.get('date', '')),
                'quality': market_entry.get('quality'),
                'timestamp': datetime.now().isoformat()
            }
            
            # Add to existing data
            market_data['market_prices'].append(new_entry)
            market_data['last_updated'] = datetime.now().isoformat()
            
            # Save updated data
            with open(self.market_data_file, 'w') as f:
                json.dump(market_data, f, indent=2)
            
            return True
            
        except Exception as e:
            print(f"Error adding market data: {e}")
            return False
    
    def add_weather_data(self, weather_entry: Dict[str, Any]) -> bool:
        """Add new weather data entry"""
        try:
            # Load existing weather data
            weather_data = self._load_weather_data()
            
            # Prepare new entry
            new_entry = {
                'region': weather_entry.get('region'),
                'temperature': float(weather_entry.get('temperature', 0)),
                'rainfall': float(weather_entry.get('rainfall', 0)),
                'humidity': int(weather_entry.get('humidity', 0)),
                'conditions': weather_entry.get('conditions'),
                'date': weather_entry.get('date').isoformat() if weather_entry.get('date') and hasattr(weather_entry.get('date'), 'isoformat') else str(weather_entry.get('date', '')),
                'timestamp': datetime.now().isoformat()
            }
            
            # Add to existing data
            weather_data['weather_records'].append(new_entry)
            weather_data['last_updated'] = datetime.now().isoformat()
            
            # Save updated data
            with open(self.weather_data_file, 'w') as f:
                json.dump(weather_data, f, indent=2)
            
            return True
            
        except Exception as e:
            print(f"Error adding weather data: {e}")
            return False
    
    def add_consumer_trend(self, trend_entry: Dict[str, Any]) -> bool:
        """Add new consumer trend data"""
        try:
            # Load existing data
            market_data = self._load_market_data()
            
            # Prepare new entry
            new_entry = {
                'type': trend_entry.get('type'),
                'crop': trend_entry.get('crop'),
                'impact': int(trend_entry.get('impact', 5)),
                'description': trend_entry.get('description'),
                'date': trend_entry.get('date').isoformat() if trend_entry.get('date') and hasattr(trend_entry.get('date'), 'isoformat') else str(trend_entry.get('date', '')),
                'timestamp': datetime.now().isoformat()
            }
            
            # Add to existing data
            market_data['consumer_trends'].append(new_entry)
            market_data['last_updated'] = datetime.now().isoformat()
            
            # Save updated data
            with open(self.market_data_file, 'w') as f:
                json.dump(market_data, f, indent=2)
            
            return True
            
        except Exception as e:
            print(f"Error adding consumer trend: {e}")
            return False
    
    def get_recent_updates(self) -> List[Dict[str, Any]]:
        """Get recent market updates for dashboard"""
        try:
            market_data = self._load_market_data()
            recent_updates = []
            
            # Get recent market prices
            recent_prices = sorted(
                market_data.get("market_prices", []),
                key=lambda x: x.get('timestamp', ''),
                reverse=True
            )[:5]
            
            for price_record in recent_prices:
                try:
                    record_date = datetime.fromisoformat(price_record.get('date', ''))
                    recent_updates.append({
                        'crop': price_record.get('crop', 'Unknown'),
                        'date': record_date.strftime('%Y-%m-%d'),
                        'summary': f"Price: ${price_record.get('price', 0):.2f}, Volume: {price_record.get('volume', 0):,}",
                        'price_change': f"${price_record.get('price', 0):.2f}"
                    })
                except Exception:
                    continue
            
            # If no real updates, generate sample updates
            if not recent_updates:
                crops = self.apy_loader.get_available_crops()[:3]
                for crop in crops:
                    recent_updates.append({
                        'crop': crop,
                        'date': datetime.now().strftime('%Y-%m-%d'),
                        'summary': f"Market activity detected for {crop}",
                        'price_change': f"+${np.random.uniform(1, 10):.2f}"
                    })
            
            return recent_updates
            
        except Exception as e:
            print(f"Error getting recent updates: {e}")
            return []
    
    def _load_market_data(self) -> Dict[str, Any]:
        """Load market data from file"""
        try:
            with open(self.market_data_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading market data: {e}")
            return {"market_prices": [], "consumer_trends": [], "last_updated": datetime.now().isoformat()}
    
    def _load_weather_data(self) -> Dict[str, Any]:
        """Load weather data from file"""
        try:
            with open(self.weather_data_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading weather data: {e}")
            return {"weather_records": [], "last_updated": datetime.now().isoformat()}
    
    def get_weather_data(self, region: str, start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
        """Get weather data for a specific region and date range"""
        try:
            weather_data = self._load_weather_data()
            
            # Filter weather records
            filtered_records = []
            for record in weather_data.get("weather_records", []):
                if record.get("region") == region:
                    try:
                        record_date = datetime.fromisoformat(record.get("date", ""))
                        if start_date <= record_date <= end_date:
                            filtered_records.append(record)
                    except Exception:
                        continue
            
            if filtered_records:
                return pd.DataFrame(filtered_records)
            else:
                # Generate synthetic weather data
                return self._generate_synthetic_weather_data(region, start_date, end_date)
                
        except Exception as e:
            print(f"Error getting weather data: {e}")
            return None
    
    def _generate_synthetic_weather_data(self, region: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Generate synthetic weather data"""
        try:
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            
            # Regional base parameters
            regional_params = {
                'Midwest': {'base_temp': 65, 'base_rainfall': 1.2, 'base_humidity': 65},
                'Great Plains': {'base_temp': 70, 'base_rainfall': 0.8, 'base_humidity': 55},
                'California': {'base_temp': 72, 'base_rainfall': 0.3, 'base_humidity': 50},
                'Southeast': {'base_temp': 75, 'base_rainfall': 1.8, 'base_humidity': 75}
            }
            
            params = regional_params.get(region, {'base_temp': 70, 'base_rainfall': 1.0, 'base_humidity': 60})
            
            weather_data = []
            
            for i, date in enumerate(date_range):
                day_of_year = date.timetuple().tm_yday
                
                # Seasonal temperature variation
                seasonal_temp = params['base_temp'] + 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
                temp = seasonal_temp + np.random.normal(0, 5)
                
                # Seasonal rainfall
                seasonal_rain = params['base_rainfall'] * (1 + 0.5 * np.sin(2 * np.pi * day_of_year / 365))
                rainfall = max(0, seasonal_rain + np.random.normal(0, 0.3))
                
                # Humidity
                humidity = params['base_humidity'] + np.random.normal(0, 10)
                humidity = np.clip(humidity, 20, 95)
                
                # Conditions
                conditions = np.random.choice(['Clear', 'Partly Cloudy', 'Cloudy', 'Rainy'], 
                                            p=[0.4, 0.3, 0.2, 0.1])
                
                weather_data.append({
                    'region': region,
                    'date': date,
                    'temperature': temp,
                    'rainfall': rainfall,
                    'humidity': humidity,
                    'conditions': conditions
                })
            
            return pd.DataFrame(weather_data)
            
        except Exception as e:
            print(f"Error generating synthetic weather data: {e}")
            return pd.DataFrame()
