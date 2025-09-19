import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, Optional

class CropForecaster:
    """AI-powered crop demand forecasting"""
    
    def __init__(self, apy_loader):
        self.apy_loader = apy_loader
    
    def generate_forecast(self, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Generate demand forecast based on parameters"""
        try:
            crop = params.get('crop', 'Unknown')
            weeks = params.get('weeks', 6)
            seasonal_weight = params.get('seasonal_weight', 0.7)
            market_sentiment = params.get('market_sentiment', 'Neutral')
            supply_disruption = params.get('supply_disruption', 0.2)
            
            # Generate forecast dates
            start_date = datetime.now()
            forecast_dates = [start_date + timedelta(weeks=i) for i in range(weeks)]
            
            # Base demand (normalized to 100)
            base_demand = 100
            
            # Generate forecasted values
            forecast_values = []
            demand_changes = []
            
            for i, date in enumerate(forecast_dates):
                # Seasonal effect
                seasonal_factor = np.sin(2 * np.pi * (date.month / 12)) * seasonal_weight
                
                # Market sentiment effect
                sentiment_multiplier = {'Bullish': 1.2, 'Neutral': 1.0, 'Bearish': 0.8}.get(market_sentiment, 1.0)
                
                # Supply disruption effect
                disruption_effect = 1 + (supply_disruption * np.random.uniform(0.8, 1.2))
                
                # Time trend (slight growth over time)
                time_trend = 1 + (i * 0.02)
                
                # Random noise
                noise = np.random.normal(0, 0.05)
                
                # Calculate forecasted demand
                demand = base_demand * (1 + seasonal_factor + noise) * sentiment_multiplier * disruption_effect * time_trend
                demand = max(0, demand)  # Ensure non-negative
                
                forecast_values.append(demand)
                
                # Calculate change from previous week
                if i > 0:
                    change = ((demand - forecast_values[i-1]) / forecast_values[i-1]) * 100
                else:
                    change = 0
                demand_changes.append(change)
            
            # Find peak demand week
            peak_week = np.argmax(forecast_values) + 1
            
            # Calculate average change
            avg_change = np.mean([abs(change) for change in demand_changes if change != 0])
            
            # Calculate confidence score based on various factors
            confidence = self._calculate_confidence(params)
            
            return {
                'crop': crop,
                'dates': forecast_dates,
                'values': forecast_values,
                'changes': demand_changes,
                'peak_week': peak_week,
                'avg_change': avg_change,
                #'confidence': confidence,
                'market_sentiment': market_sentiment,
                'base_demand': base_demand
            }
            
        except Exception as e:
            print(f"Error generating forecast: {e}")
            return None
    
    def _calculate_confidence(self, params: Dict[str, Any]) -> float:
        """Calculate forecast confidence based on input parameters"""
        try:
            # Base confidence
            confidence = 0.7
            
            # Adjust based on forecast horizon
            weeks = params.get('weeks', 6)
            if weeks <= 4:
                confidence += 0.1  # Higher confidence for shorter periods
            elif weeks > 8:
                confidence -= 0.1  # Lower confidence for longer periods
            
            # Adjust based on data availability
            if params.get('include_weather', False):
                confidence += 0.05
            if params.get('include_economic', False):
                confidence += 0.05
            
            # Adjust based on market volatility
            supply_disruption = params.get('supply_disruption', 0.2)
            if supply_disruption < 0.1:
                confidence += 0.05  # Stable supply increases confidence
            elif supply_disruption > 0.5:
                confidence -= 0.1  # High disruption reduces confidence
            
            # Ensure confidence is within bounds
            confidence = max(0.3, min(0.95, confidence))
            
            return confidence
            
        except Exception as e:
            print(f"Error calculating confidence: {e}")
            return 0.7  # Default confidence