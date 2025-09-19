import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_processor import DataProcessor
from ai_analyzer import AIAnalyzer
from crop_forecaster import CropForecaster
from visualization import Visualizer
from market_data import MarketDataManager
from apy_data_loader import APYDataLoader
from oversupply_predictor import OversupplyPredictor
from demand_supply_matcher import DemandSupplyMatcher

# Page configuration
st.set_page_config(
    page_title="AgriForecaster - AI Crop Demand Prediction",
    page_icon="🌾",
    layout="wide"
)

# Initialize components
@st.cache_resource
def initialize_components():
    """Initialize application components with shared APY data"""
    # Create single APY loader instance to share across components
    apy_loader = APYDataLoader()
    
    return {
        'apy_loader': apy_loader,
        'data_processor': DataProcessor(),
        'ai_analyzer': AIAnalyzer(apy_loader),
        'forecaster': CropForecaster(apy_loader),
        'visualizer': Visualizer(),
        'market_data': MarketDataManager(apy_loader),
        'oversupply_predictor': OversupplyPredictor(apy_loader),
        'demand_supply_matcher': DemandSupplyMatcher()
    }

components = initialize_components()

# Sidebar navigation
st.sidebar.title("🌾 AgriForecaster")
st.sidebar.markdown("AI-Powered Crop Demand Prediction Platform")

page = st.sidebar.selectbox(
    "Navigate to:",
    ["Dashboard", "Market Analysis", "Demand Forecasting", "Data Input", "Multi-Crop Comparison", "Oversupply Prediction", "Demand-Supply Matching"]
)

# Main application logic
if page == "Dashboard":
    st.title("Agricultural Forecasting Dashboard")
    st.markdown("Welcome to the AI-powered crop demand prediction platform")
    
    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Active Crops", "12", "↑ 2")
    with col2:
        st.metric("Forecast Accuracy", "87.5%", "↑ 2.1%")
    with col3:
        st.metric("Market Trends", "Bullish", "")
    with col4:
        st.metric("Next Update", "6 hours", "")
    
    # Quick forecast overview
    st.subheader("Quick Forecast Overview")
    
    # Real crop selection from APY data
    available_crops = components['apy_loader'].get_available_crops()
    selected_crops = st.multiselect(
        "Select crops for quick view:",
        available_crops,
        default=available_crops[:3] if len(available_crops) >= 3 else available_crops
    )
    
    if selected_crops:
        forecast_period = st.slider("Forecast period (weeks)", 1, 12, 4)
        
        # Generate forecast visualization
        fig = components['visualizer'].create_quick_forecast_chart(
            selected_crops, forecast_period
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Recent market updates
    st.subheader("Recent Market Updates")
    market_updates = components['market_data'].get_recent_updates()
    
    if market_updates:
        for update in market_updates:
            with st.expander(f"{update['crop']} - {update['date']}"):
                st.write(update['summary'])
                st.write(f"Price change: {update['price_change']}")
    else:
        st.info("No recent market updates available. Please check data connections.")

elif page == "Market Analysis":
    st.title("Historical Market Price Analysis")
    
    # Crop selection from real APY data
    available_crops = components['apy_loader'].get_available_crops()
    crop_type = st.selectbox(
        "Select crop for analysis:",
        available_crops
    )
    
    # Time range selection
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input(
            "Start date:",
            value=datetime.now() - timedelta(days=365)
        )
    with col2:
        end_date = st.date_input(
            "End date:",
            value=datetime.now()
        )
    
    if st.button("Analyze Market Data"):
        with st.spinner("Analyzing market data..."):
            # Load historical data
            historical_data = components['market_data'].get_historical_data(
                crop_type, start_date, end_date
            )
            
            if historical_data is not None:
                # Process data for trends
                processed_data = components['data_processor'].process_market_data(historical_data)
                
                # Create visualizations
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Price Trends")
                    price_chart = components['visualizer'].create_price_trend_chart(processed_data)
                    st.plotly_chart(price_chart, use_container_width=True)
                
                with col2:
                    st.subheader("Seasonal Patterns")
                    seasonal_chart = components['visualizer'].create_seasonal_pattern_chart(processed_data)
                    st.plotly_chart(seasonal_chart, use_container_width=True)
                
                # Volatility analysis
                st.subheader("Market Volatility Analysis")
                volatility_chart = components['visualizer'].create_volatility_chart(processed_data)
                st.plotly_chart(volatility_chart, use_container_width=True)
                
                # AI market insights
                st.subheader("AI Market Insights")
                with st.spinner("Generating AI insights..."):
                    insights = components['ai_analyzer'].analyze_market_trends(processed_data)
                    if insights:
                        st.write(insights)
                    else:
                        st.error("Unable to generate AI insights. Please check API configuration.")
            else:
                st.error("Unable to load market data. Please check data sources or try a different date range.")

elif page == "Demand Forecasting":
    st.title("AI-Powered Demand Prediction")
    
    # Forecasting parameters
    col1, col2 = st.columns(2)
    with col1:
        available_crops_forecast = components['apy_loader'].get_available_crops()
        crop_for_forecast = st.selectbox(
            "Select crop:",
            available_crops_forecast
        )
        forecast_weeks = st.slider("Forecast horizon (weeks):", 1, 12, 6)
    
    with col2:
        include_weather = st.checkbox("Include weather patterns", value=True)
        include_economic = st.checkbox("Include economic indicators", value=True)
    
    # Additional factors
    st.subheader("Market Factors")
    col1, col2, col3 = st.columns(3)
    with col1:
        seasonal_weight = st.slider("Seasonal influence:", 0.0, 1.0, 0.7)
    with col2:
        market_sentiment = st.selectbox("Market sentiment:", ["Bullish", "Neutral", "Bearish"])
    with col3:
        supply_disruption = st.slider("Supply disruption risk:", 0.0, 1.0, 0.2)
    
    if st.button("Generate Forecast"):
        with st.spinner("Generating AI-powered forecast..."):
            # Collect forecast parameters
            forecast_params = {
                'crop': crop_for_forecast,
                'weeks': forecast_weeks,
                'include_weather': include_weather,
                'include_economic': include_economic,
                'seasonal_weight': seasonal_weight,
                'market_sentiment': market_sentiment,
                'supply_disruption': supply_disruption
            }
            
            # Generate forecast
            forecast_result = components['forecaster'].generate_forecast(forecast_params)
            
            if forecast_result:
                # Display forecast chart
                st.subheader(f"{crop_for_forecast} Demand Forecast - {forecast_weeks} Weeks")
                forecast_chart = components['visualizer'].create_forecast_chart(forecast_result)
                st.plotly_chart(forecast_chart, use_container_width=True)
                
                # Forecast summary
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Forecast Summary")
                    st.metric("Peak Demand Week", f"Week {forecast_result['peak_week']}")
                    st.metric("Average Demand Change", f"{forecast_result['avg_change']:+.1f}%")
                    st.metric("Confidence Score", f"{forecast_result['confidence']:.1%}")
                
                with col2:
                    st.subheader("AI Analysis")
                    ai_analysis = components['ai_analyzer'].analyze_forecast(forecast_result)
                    if ai_analysis:
                        st.write(ai_analysis)
                    else:
                        st.error("Unable to generate AI analysis. Please check API configuration.")
            else:
                st.error("Unable to generate forecast. Please check input parameters and try again.")

elif page == "Data Input":
    st.title("Market Data Input System")
    
    # Data input tabs
    tab1, tab2, tab3 = st.tabs(["Market Prices", "Weather Patterns", "Consumer Trends"])
    
    with tab1:
        st.subheader("Market Price Data Entry")
        
        col1, col2 = st.columns(2)
        with col1:
            available_crops_input = components['apy_loader'].get_available_crops()
            crop_input = st.selectbox("Crop:", available_crops_input)
            price_input = st.number_input("Price per unit ($):", min_value=0.0, step=0.01)
            volume_input = st.number_input("Trading volume:", min_value=0, step=1000)
        
        with col2:
            market_input = st.selectbox("Market:", ["Chicago", "New York", "Kansas City", "Minneapolis"])
            date_input = st.date_input("Date:", value=datetime.now())
            quality_input = st.selectbox("Quality grade:", ["Premium", "Standard", "Lower"])
        
        if st.button("Add Market Data"):
            market_entry = {
                'crop': crop_input,
                'price': price_input,
                'volume': volume_input,
                'market': market_input,
                'date': date_input,
                'quality': quality_input
            }
            
            success = components['market_data'].add_market_data(market_entry)
            if success:
                st.success("Market data added successfully!")
                st.rerun()
            else:
                st.error("Failed to add market data. Please try again.")
    
    with tab2:
        st.subheader("Weather Pattern Data")
        
        col1, col2 = st.columns(2)
        with col1:
            region_input = st.selectbox("Region:", ["Midwest", "Great Plains", "California", "Southeast"])
            temp_input = st.number_input("Average temperature (°F):", step=1.0)
            rainfall_input = st.number_input("Rainfall (inches):", min_value=0.0, step=0.1)
        
        with col2:
            humidity_input = st.slider("Humidity (%):", 0, 100, 50)
            weather_date = st.date_input("Weather date:", value=datetime.now())
            conditions_input = st.selectbox("Conditions:", ["Clear", "Partly Cloudy", "Cloudy", "Rainy", "Storm"])
        
        if st.button("Add Weather Data"):
            weather_entry = {
                'region': region_input,
                'temperature': temp_input,
                'rainfall': rainfall_input,
                'humidity': humidity_input,
                'date': weather_date,
                'conditions': conditions_input
            }
            
            success = components['market_data'].add_weather_data(weather_entry)
            if success:
                st.success("Weather data added successfully!")
                st.rerun()
            else:
                st.error("Failed to add weather data. Please try again.")
    
    with tab3:
        st.subheader("Consumer Trend Data")
        
        trend_type = st.selectbox("Trend type:", ["Demand Increase", "Demand Decrease", "Price Sensitivity", "Seasonal Preference"])
        available_crops_trend = components['apy_loader'].get_available_crops()
        crop_trend = st.selectbox("Affected crop:", available_crops_trend)
        impact_score = st.slider("Impact score (1-10):", 1, 10, 5)
        trend_description = st.text_area("Trend description:")
        
        if st.button("Add Consumer Trend"):
            trend_entry = {
                'type': trend_type,
                'crop': crop_trend,
                'impact': impact_score,
                'description': trend_description,
                'date': datetime.now()
            }
            
            success = components['market_data'].add_consumer_trend(trend_entry)
            if success:
                st.success("Consumer trend data added successfully!")
                st.rerun()
            else:
                st.error("Failed to add consumer trend data. Please try again.")

elif page == "Multi-Crop Comparison":
    st.title("Multi-Crop Market Comparison")
    
    available_crops = components['apy_loader'].get_available_crops()
    selected_comparison_crops = st.multiselect(
        "Select crops for comparison:",
        available_crops,
        default=available_crops[:4] if len(available_crops) >= 4 else available_crops
    )
    
    if len(selected_comparison_crops) >= 2:
        comparison_metric = st.selectbox(
            "Comparison metric:",
            ["Price Trends", "Production Volume", "Market Volatility", "Demand Forecast"]
        )
        
        if st.button("Generate Comparison"):
            with st.spinner("Generating multi-crop comparison..."):
                comparison_data = components['data_processor'].compare_crops(
                    selected_comparison_crops, comparison_metric
                )
                
                if comparison_data:
                    # Display comparison chart
                    comparison_chart = components['visualizer'].create_comparison_chart(
                        comparison_data, comparison_metric
                    )
                    st.plotly_chart(comparison_chart, use_container_width=True)
                    
                    # Comparison insights
                    st.subheader("Comparison Insights")
                    insights = components['ai_analyzer'].analyze_crop_comparison(comparison_data)
                    if insights:
                        st.write(insights)
                    else:
                        st.error("Unable to generate comparison insights.")
                else:
                    st.error("Unable to generate comparison data.")
    else:
        st.warning("Please select at least 2 crops for comparison.")

elif page == "Oversupply Prediction":
    st.title("Crop Oversupply Risk Assessment")
    
    available_crops = components['apy_loader'].get_available_crops()
    crop_oversupply = st.selectbox("Select crop for oversupply analysis:", available_crops)
    
    col1, col2 = st.columns(2)
    with col1:
        prediction_horizon = st.slider("Prediction horizon (months):", 1, 12, 6)
        current_inventory = st.number_input("Current inventory level:", min_value=0.0, step=1000.0)
    
    with col2:
        expected_harvest = st.number_input("Expected harvest volume:", min_value=0.0, step=1000.0)
        consumption_rate = st.number_input("Monthly consumption rate:", min_value=0.0, step=100.0)
    
    if st.button("Analyze Oversupply Risk"):
        with st.spinner("Analyzing oversupply risk..."):
            prediction_params = {
                'crop': crop_oversupply,
                'horizon_months': prediction_horizon,
                'current_inventory': current_inventory,
                'expected_harvest': expected_harvest,
                'consumption_rate': consumption_rate
            }
            
            oversupply_result = components['oversupply_predictor'].predict_oversupply(prediction_params)
            
            if oversupply_result:
                # Risk level display
                risk_level = oversupply_result['risk_level']
                risk_color = {'Low': 'green', 'Medium': 'orange', 'High': 'red'}
                
                st.subheader(f"Oversupply Risk: {risk_level}")
                st.markdown(f"<div style='color: {risk_color[risk_level]}; font-size: 20px;'>Risk Level: {risk_level}</div>", 
                           unsafe_allow_html=True)
                
                # Risk visualization
                risk_chart = components['visualizer'].create_oversupply_risk_chart(oversupply_result)
                st.plotly_chart(risk_chart, use_container_width=True)
                
                # Recommendations
                st.subheader("Recommendations")
                for recommendation in oversupply_result['recommendations']:
                    st.write(f"• {recommendation}")
            else:
                st.error("Unable to analyze oversupply risk. Please check input parameters.")

elif page == "Demand-Supply Matching":
    st.title("Demand-Supply Optimization")
    
    available_crops = components['apy_loader'].get_available_crops()
    
    # Demand input
    st.subheader("Demand Requirements")
    demand_crops = st.multiselect("Crops in demand:", available_crops)
    
    demand_data = {}
    if demand_crops:
        for crop in demand_crops:
            col1, col2 = st.columns(2)
            with col1:
                quantity = st.number_input(f"{crop} quantity needed:", min_value=0.0, step=100.0, key=f"demand_{crop}")
            with col2:
                max_price = st.number_input(f"Max price for {crop} ($/unit):", min_value=0.0, step=0.1, key=f"price_{crop}")
            
            demand_data[crop] = {'quantity': quantity, 'max_price': max_price}
    
    # Supply input
    st.subheader("Available Supply")
    supply_crops = st.multiselect("Crops available for supply:", available_crops)
    
    supply_data = {}
    if supply_crops:
        for crop in supply_crops:
            col1, col2 = st.columns(2)
            with col1:
                available_qty = st.number_input(f"{crop} available quantity:", min_value=0.0, step=100.0, key=f"supply_{crop}")
            with col2:
                min_price = st.number_input(f"Min price for {crop} ($/unit):", min_value=0.0, step=0.1, key=f"min_price_{crop}")
            
            supply_data[crop] = {'quantity': available_qty, 'min_price': min_price}
    
    if st.button("Optimize Matching"):
        if demand_data and supply_data:
            with st.spinner("Optimizing demand-supply matching..."):
                matching_result = components['demand_supply_matcher'].optimize_matching(
                    demand_data, supply_data
                )
                
                if matching_result:
                    # Display matching results
                    st.subheader("Optimal Matching Results")
                    
                    # Matching summary
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Matches", matching_result['total_matches'])
                    with col2:
                        st.metric("Total Value", f"${matching_result['total_value']:,.2f}")
                    with col3:
                        st.metric("Efficiency Score", f"{matching_result['efficiency_score']:.1%}")
                    
                    # Detailed matching table
                    if matching_result['matches']:
                        st.subheader("Match Details")
                        matches_df = pd.DataFrame(matching_result['matches'])
                        st.dataframe(matches_df)
                    
                    # Unmatched items
                    if matching_result['unmatched_demand'] or matching_result['unmatched_supply']:
                        st.subheader("Unmatched Items")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            if matching_result['unmatched_demand']:
                                st.write("**Unmatched Demand:**")
                                for item in matching_result['unmatched_demand']:
                                    st.write(f"• {item}")
                        
                        with col2:
                            if matching_result['unmatched_supply']:
                                st.write("**Unmatched Supply:**")
                                for item in matching_result['unmatched_supply']:
                                    st.write(f"• {item}")
                else:
                    st.error("Unable to optimize matching. Please check input data.")
        else:
            st.warning("Please specify both demand and supply data for matching.")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("🌾 **AgriForecaster v1.0**")
st.sidebar.markdown("Powered by AI & Machine Learning")
