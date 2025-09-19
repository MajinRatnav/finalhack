import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Optional, Dict, Any
import json
import os

class APYDataLoader:
    """Agricultural Production Yield (APY) data loader and manager"""
    
    def __init__(self):
        self.production_data = None
        self.available_crops = []
        self.available_states = []
        
        # Create data directory
        os.makedirs("data", exist_ok=True)
        
        # Initialize data
        self._initialize_apy_data()
    
    def _initialize_apy_data(self):
        """Initialize APY data with sample agricultural data"""
        try:
            # Load existing data or create sample data
            apy_file = "data/apy_data.json"
            
            if os.path.exists(apy_file):
                self._load_existing_data(apy_file)
            else:
                self._create_sample_data()
                self._save_data(apy_file)
                
        except Exception as e:
            print(f"Error initializing APY data: {e}")
            self._create_sample_data()
    
    def _load_existing_data(self, file_path: str):
        """Load existing APY data from file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                self.production_data = pd.DataFrame(data)
                self._extract_available_options()
                
        except Exception as e:
            print(f"Error loading existing data: {e}")
            self._create_sample_data()
    
    def _create_sample_data(self):
        """Create sample APY data for demonstration"""
        try:
            # Sample crops commonly grown in different regions
            crops = ['Rice', 'Wheat', 'Corn', 'Barley', 'Cotton', 'Soybean', 'Sugarcane', 'Potato', 'Tomato', 'Onion']
            states = ['California', 'Texas', 'Iowa', 'Illinois', 'Nebraska', 'Kansas', 'Minnesota', 'Indiana', 'Ohio', 'Wisconsin']
            years = list(range(2018, 2025))
            
            production_records = []
            
            for crop in crops:
                for state in states:
                    for year in years:
                        # Generate realistic production data
                        base_area = np.random.uniform(10000, 100000)  # Hectares
                        base_productivity = self._get_base_productivity(crop)  # Tons per hectare
                        
                        # Add year-over-year variations
                        area_variation = np.random.normal(1, 0.1)  # 10% standard deviation
                        productivity_variation = np.random.normal(1, 0.15)  # 15% standard deviation
                        
                        area = max(1000, base_area * area_variation)
                        productivity = max(0.5, base_productivity * productivity_variation)
                        production = area * productivity
                        
                        record = {
                            'Crop': crop,
                            'State': state,
                            'Year': year,
                            'Area': round(area, 2),
                            'Production': round(production, 2),
                            'Productivity': round(productivity, 2)
                        }
                        production_records.append(record)
            
            self.production_data = pd.DataFrame(production_records)
            self._extract_available_options()
            
        except Exception as e:
            print(f"Error creating sample data: {e}")
            # Fallback minimal data
            self.available_crops = ['Rice', 'Wheat', 'Corn']
            self.available_states = ['California', 'Texas', 'Iowa']
    
    def _get_base_productivity(self, crop: str) -> float:
        """Get base productivity for different crops (tons/hectare)"""
        productivity_map = {
            'Rice': 4.2,
            'Wheat': 3.1,
            'Corn': 6.8,
            'Barley': 2.9,
            'Cotton': 1.8,
            'Soybean': 2.4,
            'Sugarcane': 45.0,
            'Potato': 22.0,
            'Tomato': 35.0,
            'Onion': 18.0
        }
        return productivity_map.get(crop, 3.0)  # Default productivity
    
    def _extract_available_options(self):
        """Extract available crops and states from production data"""
        try:
            if self.production_data is not None and len(self.production_data) > 0:
                self.available_crops = sorted(self.production_data['Crop'].unique().tolist())
                self.available_states = sorted(self.production_data['State'].unique().tolist())
            else:
                # Fallback options
                self.available_crops = ['Rice', 'Wheat', 'Corn', 'Barley', 'Cotton']
                self.available_states = ['California', 'Texas', 'Iowa', 'Illinois', 'Nebraska']
                
        except Exception as e:
            print(f"Error extracting options: {e}")
            # Minimal fallback
            self.available_crops = ['Rice', 'Wheat', 'Corn']
            self.available_states = ['California', 'Texas', 'Iowa']
    
    def _save_data(self, file_path: str):
        """Save APY data to file"""
        try:
            if self.production_data is not None:
                data_dict = self.production_data.to_dict('records')
                with open(file_path, 'w') as f:
                    json.dump(data_dict, f, default=str, indent=2)
                    
        except Exception as e:
            print(f"Error saving data: {e}")
    
    def get_available_crops(self) -> List[str]:
        """Get list of available crops"""
        return self.available_crops
    
    def get_available_states(self) -> List[str]:
        """Get list of available states/regions"""
        return self.available_states
    
    def get_production_data(self, crop: Optional[str] = None, state: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Get production data filtered by crop and/or state"""
        try:
            if self.production_data is None or self.production_data.empty:
                return None
            
            filtered_data = self.production_data.copy()
            
            if crop:
                filtered_data = filtered_data[filtered_data['Crop'] == crop]
            
            if state:
                filtered_data = filtered_data[filtered_data['State'] == state]
            
            return filtered_data if len(filtered_data) > 0 else None
            
        except Exception as e:
            print(f"Error getting production data: {e}")
            return None
    
    def get_crop_statistics(self, crop: str) -> Optional[Dict[str, Any]]:
        """Get statistical summary for a specific crop"""
        try:
            crop_data = self.get_production_data(crop=crop)
            
            if crop_data is None or crop_data.empty:
                return None
            
            stats = {
                'crop': crop,
                'total_states': len(crop_data['State'].unique()),
                'total_years': len(crop_data['Year'].unique()),
                'avg_area': crop_data['Area'].mean(),
                'total_production': crop_data['Production'].sum(),
                'avg_productivity': crop_data['Productivity'].mean(),
                'production_trend': self._calculate_trend(crop_data, 'Production'),
                'area_trend': self._calculate_trend(crop_data, 'Area'),
                'productivity_trend': self._calculate_trend(crop_data, 'Productivity')
            }
            
            return stats
            
        except Exception as e:
            print(f"Error getting crop statistics: {e}")
            return None
    
    def _calculate_trend(self, data: pd.DataFrame, column: str) -> str:
        """Calculate trend direction for a given column"""
        try:
            yearly_avg = data.groupby('Year')[column].mean()
            
            if len(yearly_avg) < 2:
                return "Insufficient data"
            
            # Simple trend calculation
            first_half = yearly_avg.iloc[:len(yearly_avg)//2].mean()
            second_half = yearly_avg.iloc[len(yearly_avg)//2:].mean()
            
            change_percent = ((second_half - first_half) / first_half) * 100
            
            if change_percent > 5:
                return "Increasing"
            elif change_percent < -5:
                return "Decreasing"
            else:
                return "Stable"
                
        except Exception as e:
            print(f"Error calculating trend: {e}")
            return "Unknown"
    
    def get_state_production_summary(self, state: str) -> Optional[Dict[str, Any]]:
        """Get production summary for a specific state"""
        try:
            state_data = self.get_production_data(state=state)
            
            if state_data is None or state_data.empty:
                return None
            
            summary = {
                'state': state,
                'total_crops': len(state_data['Crop'].unique()),
                'dominant_crops': state_data.groupby('Crop')['Production'].sum().nlargest(5).index.tolist(),
                'total_agricultural_area': state_data.groupby('Year')['Area'].sum().mean(),
                'total_annual_production': state_data.groupby('Year')['Production'].sum().mean()
            }
            
            return summary
            
        except Exception as e:
            print(f"Error getting state summary: {e}")
            return None