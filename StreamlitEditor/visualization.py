import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional

class Visualizer:
    """Visualization utilities for agricultural data"""
    
    def __init__(self):
        self.color_palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    def create_quick_forecast_chart(self, crops: List[str], forecast_period: int):
        """Create quick forecast overview chart"""
        try:
            fig = go.Figure()
            
            for i, crop in enumerate(crops):
                # Generate sample forecast data
                weeks = list(range(1, forecast_period + 1))
                base_value = np.random.uniform(80, 120)
                trend = np.random.uniform(-0.02, 0.05)
                
                values = []
                for week in weeks:
                    value = base_value * (1 + trend * week + np.random.normal(0, 0.1))
                    values.append(max(0, value))
                
                fig.add_trace(go.Scatter(
                    x=weeks,
                    y=values,
                    mode='lines+markers',
                    name=crop,
                    line=dict(color=self.color_palette[i % len(self.color_palette)], width=2),
                    marker=dict(size=6)
                ))
            
            fig.update_layout(
                title="Quick Forecast Overview",
                xaxis_title="Weeks",
                yaxis_title="Demand Index",
                hovermode='x unified',
                height=400
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating quick forecast chart: {e}")
            return go.Figure()
    
    def create_price_trend_chart(self, data: pd.DataFrame):
        """Create price trend visualization"""
        try:
            fig = go.Figure()
            
            if 'date' in data.columns and 'price' in data.columns:
                fig.add_trace(go.Scatter(
                    x=data['date'],
                    y=data['price'],
                    mode='lines+markers',
                    name='Price',
                    line=dict(color='blue', width=2),
                    marker=dict(size=4)
                ))
                
                # Add moving average if available
                if 'price_ma_30' in data.columns:
                    fig.add_trace(go.Scatter(
                        x=data['date'],
                        y=data['price_ma_30'],
                        mode='lines',
                        name='30-Day Average',
                        line=dict(color='red', width=2, dash='dash')
                    ))
            
            fig.update_layout(
                title="Price Trend Analysis",
                xaxis_title="Date",
                yaxis_title="Price ($)",
                hovermode='x unified',
                height=400
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating price trend chart: {e}")
            return go.Figure()
    
    def create_seasonal_pattern_chart(self, data: pd.DataFrame):
        """Create seasonal pattern visualization"""
        try:
            fig = go.Figure()
            
            if 'month' in data.columns and 'price' in data.columns:
                monthly_avg = data.groupby('month')['price'].mean().reset_index()
                
                fig.add_trace(go.Bar(
                    x=monthly_avg['month'],
                    y=monthly_avg['price'],
                    name='Monthly Average Price',
                    marker_color='lightblue'
                ))
            else:
                # Generate sample seasonal data
                months = list(range(1, 13))
                seasonal_values = [100 * (1 + 0.2 * np.sin(2 * np.pi * (m - 1) / 12)) for m in months]
                
                fig.add_trace(go.Bar(
                    x=months,
                    y=seasonal_values,
                    name='Seasonal Pattern',
                    marker_color='lightgreen'
                ))
            
            fig.update_layout(
                title="Seasonal Price Patterns",
                xaxis_title="Month",
                yaxis_title="Average Price ($)",
                height=400
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating seasonal pattern chart: {e}")
            return go.Figure()
    
    def create_volatility_chart(self, data: pd.DataFrame):
        """Create volatility analysis chart"""
        try:
            fig = go.Figure()
            
            if 'date' in data.columns and 'price_volatility' in data.columns:
                fig.add_trace(go.Scatter(
                    x=data['date'],
                    y=data['price_volatility'],
                    mode='lines',
                    fill='tonexty',
                    name='Price Volatility',
                    line=dict(color='orange', width=2)
                ))
            else:
                # Generate sample volatility data
                dates = pd.date_range(start='2024-01-01', periods=100, freq='D')
                volatility = np.random.exponential(scale=10, size=100)
                
                fig.add_trace(go.Scatter(
                    x=dates,
                    y=volatility,
                    mode='lines',
                    fill='tonexty',
                    name='Price Volatility',
                    line=dict(color='orange', width=2)
                ))
            
            fig.update_layout(
                title="Market Volatility Analysis",
                xaxis_title="Date",
                yaxis_title="Volatility ($)",
                height=400
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating volatility chart: {e}")
            return go.Figure()
    
    def create_forecast_chart(self, forecast_result: Dict[str, Any]):
        """Create demand forecast visualization"""
        try:
            fig = go.Figure()
            
            dates = forecast_result.get('dates', [])
            values = forecast_result.get('values', [])
            
            if dates and values:
                # Main forecast line
                fig.add_trace(go.Scatter(
                    x=dates,
                    y=values,
                    mode='lines+markers',
                    name='Demand Forecast',
                    line=dict(color='blue', width=3),
                    marker=dict(size=8)
                ))
                
                # Add confidence bands (simplified)
                confidence = forecast_result.get('confidence', 0.8)
                upper_bound = [v * (1 + (1 - confidence) * 0.5) for v in values]
                lower_bound = [v * (1 - (1 - confidence) * 0.5) for v in values]
                
                fig.add_trace(go.Scatter(
                    x=dates,
                    y=upper_bound,
                    mode='lines',
                    line=dict(width=0),
                    showlegend=False
                ))
                
                fig.add_trace(go.Scatter(
                    x=dates,
                    y=lower_bound,
                    mode='lines',
                    fill='tonexty',
                    fillcolor='rgba(0,100,80,0.2)',
                    line=dict(width=0),
                    name='Confidence Band'
                ))
            
            crop = forecast_result.get('crop', 'Crop')
            fig.update_layout(
                title=f"{crop} Demand Forecast",
                xaxis_title="Date",
                yaxis_title="Demand Index",
                hovermode='x unified',
                height=500
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating forecast chart: {e}")
            return go.Figure()
    
    def create_crop_comparison_chart(self, comparison_data: List[Dict[str, Any]], metric: str):
        """Create crop comparison visualization"""
        try:
            if not comparison_data:
                return go.Figure()
            
            crops = [item['crop'] for item in comparison_data]
            
            # Select metric for comparison
            if metric == "Price trends":
                values = [item.get('price_trend', 1.0) * 100 for item in comparison_data]
                y_title = "Price Index"
            elif metric == "Production volume":
                values = [item.get('production_volume', 1000) for item in comparison_data]
                y_title = "Production (units)"
            elif metric == "Market demand":
                values = [item.get('market_demand', 1.0) * 100 for item in comparison_data]
                y_title = "Demand Index"
            else:  # Volatility
                values = [item.get('volatility', 0.2) * 100 for item in comparison_data]
                y_title = "Volatility %"
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=crops,
                y=values,
                name=metric,
                marker_color=px.colors.qualitative.Set1[:len(crops)]
            ))
            
            fig.update_layout(
                title=f"Crop Comparison - {metric}",
                xaxis_title="Crops",
                yaxis_title=y_title,
                height=400
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating comparison chart: {e}")
            return go.Figure()
    
    def create_market_share_chart(self, comparison_data: List[Dict[str, Any]]):
        """Create market share pie chart"""
        try:
            if not comparison_data:
                return go.Figure()
            
            crops = [item['crop'] for item in comparison_data]
            volumes = [item.get('production_volume', 1000) for item in comparison_data]
            
            fig = go.Figure(data=[go.Pie(
                labels=crops,
                values=volumes,
                hole=0.3
            )])
            
            fig.update_layout(
                title="Market Share Distribution",
                height=400
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating market share chart: {e}")
            return go.Figure()