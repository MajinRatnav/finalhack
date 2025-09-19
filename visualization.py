import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional

class Visualizer:
    """Plotly-based visualization components for agricultural data"""
    
    def __init__(self):
        self.color_palette = {
            'primary': '#2E8B57',      # Sea Green
            'secondary': '#DAA520',    # Goldenrod  
            'success': '#32CD32',      # Lime Green
            'warning': '#FF8C00',      # Dark Orange
            'danger': '#DC143C',       # Crimson
            'info': '#4682B4',         # Steel Blue
            'light': '#F5F5DC',        # Beige
            'dark': '#2F4F4F'          # Dark Slate Gray
        }
    
    def create_quick_forecast_chart(self, crops: List[str], forecast_period: int) -> go.Figure:
        """Create quick forecast visualization for dashboard"""
        try:
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Demand Forecast', 'Price Trends'),
                vertical_spacing=0.1
            )
            
            # Generate forecast data for each crop
            weeks = list(range(1, forecast_period + 1))
            
            for i, crop in enumerate(crops):
                # Simulate demand forecast
                base_demand = np.random.uniform(5000, 20000)
                growth_rate = np.random.uniform(-0.02, 0.05)
                seasonal_factor = np.sin(2 * np.pi * np.array(weeks) / 52) * 0.2 + 1
                noise = np.random.normal(0, 0.05, len(weeks))
                
                demand_forecast = [base_demand * (1 + growth_rate) ** w * s * (1 + n) 
                                 for w, s, n in zip(weeks, seasonal_factor, noise)]
                
                # Simulate price trends
                base_price = np.random.uniform(80, 150)
                price_trend = [base_price * (1 + np.random.uniform(-0.03, 0.03)) ** w 
                              for w in weeks]
                
                # Add demand forecast trace
                fig.add_trace(
                    go.Scatter(
                        x=weeks,
                        y=demand_forecast,
                        mode='lines+markers',
                        name=f'{crop} Demand',
                        line=dict(color=px.colors.qualitative.Set1[i % len(px.colors.qualitative.Set1)])
                    ),
                    row=1, col=1
                )
                
                # Add price trend trace
                fig.add_trace(
                    go.Scatter(
                        x=weeks,
                        y=price_trend,
                        mode='lines+markers',
                        name=f'{crop} Price',
                        line=dict(
                            color=px.colors.qualitative.Set1[i % len(px.colors.qualitative.Set1)],
                            dash='dash'
                        )
                    ),
                    row=2, col=1
                )
            
            # Update layout
            fig.update_layout(
                height=600,
                title_text=f"Quick Forecast Overview - {forecast_period} Week Horizon",
                title_x=0.5,
                showlegend=True,
                template='plotly_white'
            )
            
            fig.update_xaxes(title_text="Weeks", row=2, col=1)
            fig.update_yaxes(title_text="Demand (units)", row=1, col=1)
            fig.update_yaxes(title_text="Price ($)", row=2, col=1)
            
            return fig
            
        except Exception as e:
            print(f"Error creating quick forecast chart: {e}")
            return self._create_empty_chart("Quick Forecast Chart Error")
    
    def create_price_trend_chart(self, processed_data: Dict[str, Any]) -> go.Figure:
        """Create price trend visualization"""
        try:
            if not processed_data or 'raw_data' not in processed_data:
                return self._create_empty_chart("No price data available")
            
            data = processed_data['raw_data']
            
            fig = go.Figure()
            
            # Main price line
            fig.add_trace(
                go.Scatter(
                    x=data['date'],
                    y=data['price'],
                    mode='lines',
                    name='Price',
                    line=dict(color=self.color_palette['primary'], width=2)
                )
            )
            
            # Moving averages if available
            if 'price_ma_7' in data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=data['date'],
                        y=data['price_ma_7'],
                        mode='lines',
                        name='7-day MA',
                        line=dict(color=self.color_palette['info'], width=1, dash='dot')
                    )
                )
            
            if 'price_ma_30' in data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=data['date'],
                        y=data['price_ma_30'],
                        mode='lines',
                        name='30-day MA',
                        line=dict(color=self.color_palette['warning'], width=1, dash='dash')
                    )
                )
            
            fig.update_layout(
                title='Price Trend Analysis',
                xaxis_title='Date',
                yaxis_title='Price ($)',
                template='plotly_white',
                height=400,
                hovermode='x unified'
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating price trend chart: {e}")
            return self._create_empty_chart("Price Trend Chart Error")
    
    def create_seasonal_pattern_chart(self, processed_data: Dict[str, Any]) -> go.Figure:
        """Create seasonal pattern visualization"""
        try:
            if not processed_data or 'seasonal_patterns' not in processed_data:
                return self._create_empty_chart("No seasonal data available")
            
            seasonal_patterns = processed_data['seasonal_patterns']
            
            months = list(seasonal_patterns.keys())
            avg_prices = [seasonal_patterns[month]['mean'] for month in months]
            std_prices = [seasonal_patterns[month]['std'] for month in months]
            
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            
            fig = go.Figure()
            
            # Add main seasonal line
            fig.add_trace(
                go.Scatter(
                    x=[month_names[m-1] for m in months],
                    y=avg_prices,
                    mode='lines+markers',
                    name='Average Price',
                    line=dict(color=self.color_palette['primary'], width=3),
                    marker=dict(size=8)
                )
            )
            
            # Add error bands for standard deviation
            upper_bound = [avg + std for avg, std in zip(avg_prices, std_prices)]
            lower_bound = [avg - std for avg, std in zip(avg_prices, std_prices)]
            
            fig.add_trace(
                go.Scatter(
                    x=[month_names[m-1] for m in months] + [month_names[m-1] for m in months[::-1]],
                    y=upper_bound + lower_bound[::-1],
                    fill='toself',
                    fillcolor='rgba(46, 139, 87, 0.2)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name='Price Range (±1σ)',
                    showlegend=True
                )
            )
            
            fig.update_layout(
                title='Seasonal Price Patterns',
                xaxis_title='Month',
                yaxis_title='Average Price ($)',
                template='plotly_white',
                height=400,
                hovermode='x'
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating seasonal pattern chart: {e}")
            return self._create_empty_chart("Seasonal Pattern Chart Error")
    
    def create_volatility_chart(self, processed_data: Dict[str, Any]) -> go.Figure:
        """Create volatility analysis chart"""
        try:
            if not processed_data or 'raw_data' not in processed_data:
                return self._create_empty_chart("No volatility data available")
            
            data = processed_data['raw_data']
            
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Price Volatility Over Time', 'Volatility Distribution'),
                vertical_spacing=0.15
            )
            
            # Volatility over time
            if 'volatility' in data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=data['date'],
                        y=data['volatility'],
                        mode='lines',
                        name='Volatility',
                        line=dict(color=self.color_palette['warning'], width=2),
                        fill='tonexty'
                    ),
                    row=1, col=1
                )
                
                # Volatility histogram
                fig.add_trace(
                    go.Histogram(
                        x=data['volatility'].dropna(),
                        nbinsx=20,
                        name='Volatility Distribution',
                        marker_color=self.color_palette['info']
                    ),
                    row=2, col=1
                )
            
            fig.update_layout(
                height=600,
                title_text="Market Volatility Analysis",
                template='plotly_white',
                showlegend=True
            )
            
            fig.update_xaxes(title_text="Date", row=1, col=1)
            fig.update_xaxes(title_text="Volatility", row=2, col=1)
            fig.update_yaxes(title_text="Volatility", row=1, col=1)
            fig.update_yaxes(title_text="Frequency", row=2, col=1)
            
            return fig
            
        except Exception as e:
            print(f"Error creating volatility chart: {e}")
            return self._create_empty_chart("Volatility Chart Error")
    
    def create_forecast_chart(self, forecast_result: Dict[str, Any]) -> go.Figure:
        """Create demand forecast visualization"""
        try:
            if not forecast_result or 'forecast_data' not in forecast_result:
                return self._create_empty_chart("No forecast data available")
            
            forecast_data = forecast_result['forecast_data']
            
            weeks = [item['week'] for item in forecast_data]
            demands = [item['predicted_demand'] for item in forecast_data]
            confidences = [item['confidence'] for item in forecast_data]
            
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=(
                    f"Demand Forecast - {forecast_result.get('crop', 'Unknown Crop')}",
                    'Forecast Confidence'
                ),
                vertical_spacing=0.12
            )
            
            # Main demand forecast
            fig.add_trace(
                go.Scatter(
                    x=weeks,
                    y=demands,
                    mode='lines+markers',
                    name='Predicted Demand',
                    line=dict(color=self.color_palette['primary'], width=3),
                    marker=dict(size=8)
                ),
                row=1, col=1
            )
            
            # Confidence intervals
            confidence_upper = [d * (1 + (1 - c) * 0.2) for d, c in zip(demands, confidences)]
            confidence_lower = [d * (1 - (1 - c) * 0.2) for d, c in zip(demands, confidences)]
            
            fig.add_trace(
                go.Scatter(
                    x=weeks + weeks[::-1],
                    y=confidence_upper + confidence_lower[::-1],
                    fill='toself',
                    fillcolor='rgba(46, 139, 87, 0.2)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name='Confidence Interval',
                    showlegend=True
                ),
                row=1, col=1
            )
            
            # Confidence scores
            fig.add_trace(
                go.Scatter(
                    x=weeks,
                    y=[c * 100 for c in confidences],  # Convert to percentage
                    mode='lines+markers',
                    name='Confidence %',
                    line=dict(color=self.color_palette['info'], width=2),
                    marker=dict(size=6)
                ),
                row=2, col=1
            )
            
            # Highlight peak demand
            if 'peak_week' in forecast_result:
                peak_week = forecast_result['peak_week']
                peak_demand = forecast_result.get('peak_demand', max(demands))
                
                fig.add_trace(
                    go.Scatter(
                        x=[peak_week],
                        y=[peak_demand],
                        mode='markers',
                        name='Peak Demand',
                        marker=dict(
                            color=self.color_palette['danger'],
                            size=15,
                            symbol='star'
                        )
                    ),
                    row=1, col=1
                )
            
            fig.update_layout(
                height=600,
                title_text=f"Demand Forecast Analysis - {forecast_result.get('weeks', 'N/A')} Week Horizon",
                template='plotly_white',
                showlegend=True
            )
            
            fig.update_xaxes(title_text="Weeks", row=2, col=1)
            fig.update_yaxes(title_text="Demand (units)", row=1, col=1)
            fig.update_yaxes(title_text="Confidence (%)", row=2, col=1)
            
            return fig
            
        except Exception as e:
            print(f"Error creating forecast chart: {e}")
            return self._create_empty_chart("Forecast Chart Error")
    
    def create_comparison_chart(self, comparison_data: Dict[str, Any], metric: str) -> go.Figure:
        """Create multi-crop comparison visualization"""
        try:
            if not comparison_data or 'data' not in comparison_data:
                return self._create_empty_chart("No comparison data available")
            
            crops = comparison_data.get('crops', [])
            data = comparison_data['data']
            
            if metric == "Price Trends":
                fig = go.Figure()
                
                for crop in crops:
                    if crop in data and 'dates' in data[crop] and 'values' in data[crop]:
                        fig.add_trace(
                            go.Scatter(
                                x=data[crop]['dates'],
                                y=data[crop]['values'],
                                mode='lines',
                                name=f'{crop}',
                                line=dict(width=2)
                            )
                        )
                
                fig.update_layout(
                    title=f'Price Trends Comparison - {len(crops)} Crops',
                    xaxis_title='Date',
                    yaxis_title='Price ($)',
                    template='plotly_white',
                    height=500
                )
            
            elif metric == "Production Volume":
                fig = go.Figure()
                
                for crop in crops:
                    if crop in data and 'dates' in data[crop] and 'values' in data[crop]:
                        fig.add_trace(
                            go.Bar(
                                x=data[crop]['dates'],
                                y=data[crop]['values'],
                                name=f'{crop}',
                                opacity=0.7
                            )
                        )
                
                fig.update_layout(
                    title=f'Production Volume Comparison - {len(crops)} Crops',
                    xaxis_title='Month',
                    yaxis_title='Volume (units)',
                    template='plotly_white',
                    height=500,
                    barmode='group'
                )
            
            elif metric == "Market Volatility":
                volatilities = []
                crop_names = []
                
                for crop in crops:
                    if crop in data and 'avg_volatility' in data[crop]:
                        volatilities.append(data[crop]['avg_volatility'])
                        crop_names.append(crop)
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=crop_names,
                        y=volatilities,
                        marker_color=px.colors.qualitative.Set1[:len(crop_names)],
                        text=[f'{v:.2%}' for v in volatilities],
                        textposition='auto'
                    )
                ])
                
                fig.update_layout(
                    title='Market Volatility Comparison',
                    xaxis_title='Crop',
                    yaxis_title='Average Volatility',
                    template='plotly_white',
                    height=500
                )
            
            elif metric == "Demand Forecast":
                fig = go.Figure()
                
                for crop in crops:
                    if crop in data and 'forecast_weeks' in data[crop] and 'forecasted_demand' in data[crop]:
                        fig.add_trace(
                            go.Scatter(
                                x=data[crop]['forecast_weeks'],
                                y=data[crop]['forecasted_demand'],
                                mode='lines+markers',
                                name=f'{crop}',
                                line=dict(width=3)
                            )
                        )
                
                fig.update_layout(
                    title='Demand Forecast Comparison',
                    xaxis_title='Weeks',
                    yaxis_title='Forecasted Demand (units)',
                    template='plotly_white',
                    height=500
                )
            
            else:
                fig = self._create_empty_chart(f"Unsupported metric: {metric}")
            
            return fig
            
        except Exception as e:
            print(f"Error creating comparison chart: {e}")
            return self._create_empty_chart("Comparison Chart Error")
    
    def create_oversupply_risk_chart(self, oversupply_result: Dict[str, Any]) -> go.Figure:
        """Create oversupply risk visualization"""
        try:
            if not oversupply_result:
                return self._create_empty_chart("No oversupply data available")
            
            # Create risk gauge chart
            risk_level = oversupply_result.get('risk_level', 'Medium')
            risk_score = oversupply_result.get('risk_score', 0.5)
            
            risk_colors = {
                'Low': '#32CD32',      # Green
                'Medium': '#FF8C00',   # Orange  
                'High': '#DC143C'      # Red
            }
            
            fig = go.Figure()
            
            # Risk gauge
            fig.add_trace(go.Indicator(
                mode = "gauge+number+delta",
                value = risk_score * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Oversupply Risk Score"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': risk_colors.get(risk_level, '#FF8C00')},
                    'steps': [
                        {'range': [0, 33], 'color': "lightgray"},
                        {'range': [33, 67], 'color': "gray"},
                        {'range': [67, 100], 'color': "darkgray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            
            fig.update_layout(
                title=f"Oversupply Risk Assessment - {risk_level} Risk",
                template='plotly_white',
                height=400
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating oversupply risk chart: {e}")
            return self._create_empty_chart("Oversupply Risk Chart Error")
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create an empty chart with error message"""
        fig = go.Figure()
        
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text=message,
            showarrow=False,
            font=dict(size=16, color="gray")
        )
        
        fig.update_layout(
            template='plotly_white',
            height=400,
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False)
        )
        
        return fig
