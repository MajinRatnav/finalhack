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
    ["Dashboard", "Market Analysis", "Demand Forecasting", "Multi-Crop Comparison", "Oversupply Prediction", "Demand-Supply Matching"]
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

# elif page == "Data Input":
#     st.title("Market Data Input System")
    
#     # Data input tabs
#     tab1, tab2, tab3 = st.tabs(["Market Prices", "Weather Patterns", "Consumer Trends"])
    
#     with tab1:
#         st.subheader("Market Price Data Entry")
        
#         col1, col2 = st.columns(2)
#         with col1:
#             available_crops_input = components['apy_loader'].get_available_crops()
#             crop_input = st.selectbox("Crop:", available_crops_input)
#             price_input = st.number_input("Price per unit ($):", min_value=0.0, step=0.01)
#             volume_input = st.number_input("Trading volume:", min_value=0, step=1000)
        
#         with col2:
#             market_input = st.selectbox("Market:", ["Chicago", "New York", "Kansas City", "Minneapolis"])
#             date_input = st.date_input("Date:", value=datetime.now())
#             quality_input = st.selectbox("Quality grade:", ["Premium", "Standard", "Lower"])
        
#         if st.button("Add Market Data"):
#             market_entry = {
#                 'crop': crop_input,
#                 'price': price_input,
#                 'volume': volume_input,
#                 'market': market_input,
#                 'date': date_input,
#                 'quality': quality_input
#             }
            
#             success = components['market_data'].add_market_data(market_entry)
#             if success:
#                 st.success("Market data added successfully!")
#                 st.rerun()
#             else:
#                 st.error("Failed to add market data. Please try again.")
    
#     with tab2:
#         st.subheader("Weather Pattern Data")
        
#         col1, col2 = st.columns(2)
#         with col1:
#             region_input = st.selectbox("Region:", ["Midwest", "Great Plains", "California", "Southeast"])
#             temp_input = st.number_input("Average temperature (°F):", step=1.0)
#             rainfall_input = st.number_input("Rainfall (inches):", min_value=0.0, step=0.1)
        
#         with col2:
#             humidity_input = st.slider("Humidity (%):", 0, 100, 50)
#             weather_date = st.date_input("Weather date:", value=datetime.now())
#             conditions_input = st.selectbox("Conditions:", ["Clear", "Partly Cloudy", "Cloudy", "Rainy", "Storm"])
        
#         if st.button("Add Weather Data"):
#             weather_entry = {
#                 'region': region_input,
#                 'temperature': temp_input,
#                 'rainfall': rainfall_input,
#                 'humidity': humidity_input,
#                 'date': weather_date,
#                 'conditions': conditions_input
#             }
            
#             success = components['market_data'].add_weather_data(weather_entry)
#             if success:
#                 st.success("Weather data added successfully!")
#                 st.rerun()
#             else:
#                 st.error("Failed to add weather data. Please try again.")
    
#     with tab3:
#         st.subheader("Consumer Trend Data")
        
#         trend_type = st.selectbox("Trend type:", ["Demand Increase", "Demand Decrease", "Price Sensitivity", "Seasonal Preference"])
#         available_crops_trend = components['apy_loader'].get_available_crops()
#         crop_trend = st.selectbox("Affected crop:", available_crops_trend)
#         impact_score = st.slider("Impact score (1-10):", 1, 10, 5)
#         trend_description = st.text_area("Trend description:")
        
#         if st.button("Add Consumer Trend"):
#             trend_entry = {
#                 'type': trend_type,
#                 'crop': crop_trend,
#                 'impact': impact_score,
#                 'description': trend_description,
#                 'date': datetime.now()
#             }
            
#             success = components['market_data'].add_consumer_trend(trend_entry)
#             if success:
#                 st.success("Consumer trend data added successfully!")
#                 st.rerun()
#             else:
#                 st.error("Failed to add consumer trend data. Please try again.")

# elif page == "Multi-Crop Comparison":
#     st.title("Multi-Crop Market Comparison")
    
#     available_crops = components['apy_loader'].get_available_crops()
#     selected_comparison_crops = st.multiselect(
#         "Select crops for comparison:",
#         available_crops,
#         default=available_crops[:4] if len(available_crops) >= 4 else available_crops
#     )
    
#     if len(selected_comparison_crops) >= 2:
#         comparison_metric = st.selectbox(
#             "Comparison metric:",
#             ["Price Trends", "Production Volume", "Market Volatility", "Demand Forecast"]
#         )
        
#         if st.button("Generate Comparison"):
#             with st.spinner("Generating multi-crop comparison..."):
#                 comparison_data = components['data_processor'].compare_crops(
#                     selected_comparison_crops, comparison_metric
#                 )
                
#                 if comparison_data:
#                     # Display comparison chart
#                     comparison_chart = components['visualizer'].create_comparison_chart(
#                         comparison_data, comparison_metric
#                     )
#                     st.plotly_chart(comparison_chart, use_container_width=True)
                    
#                     # Comparison insights
#                     st.subheader("Comparison Insights")
#                     insights = components['ai_analyzer'].analyze_crop_comparison(comparison_data)
#                     if insights:
#                         st.write(insights)
#                     else:
#                         st.error("Unable to generate comparison insights.")
#                 else:
#                     st.error("Unable to generate comparison data.")
#     else:
#         st.warning("Please select at least 2 crops for comparison.")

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
    st.title("🤝 Farmer-Consumer Matching Platform")
    st.markdown("Connect farmers with consumers and distributors for efficient supply chain matching")
    
    # Main tabs for different user types
    tab1, tab2, tab3 = st.tabs(["👨‍🌾 Farmer Registration", "🏪 Consumer/Distributor", "🔍 View Matches"])
    
    with tab1:
        st.subheader("Register Your Crop Supply")
        
        col1, col2 = st.columns(2)
        with col1:
            farmer_name = st.text_input("Farmer/Farm Name:", key="farmer_name")
            available_crops = components['apy_loader'].get_available_crops()
            farmer_crop = st.selectbox("Crop type:", available_crops, key="farmer_crop")
            farmer_quantity = st.number_input("Available quantity (tons):", min_value=0.1, step=0.1, key="farmer_quantity")
            farmer_price = st.number_input("Expected price per ton ($):", min_value=0.0, step=10.0, key="farmer_price")
        
        with col2:
            farmer_location = st.text_input("Location (City, State):", key="farmer_location")
            farmer_harvest_date = st.date_input("Harvest/Available date:", key="farmer_harvest_date")
            farmer_quality = st.selectbox("Quality grade:", ["Premium", "Grade A", "Grade B", "Standard"], key="farmer_quality")
            farmer_contact = st.text_input("Contact information:", key="farmer_contact")
        
        # Additional details
        farmer_organic = st.checkbox("Organic certified", key="farmer_organic")
        farmer_notes = st.text_area("Additional notes (storage, transportation, etc.):", key="farmer_notes")
        
        if st.button("Register Supply"):
            farmer_data = {
                'name': farmer_name,
                'crop': farmer_crop,
                'quantity': farmer_quantity,
                'price': farmer_price,
                'location': farmer_location,
                'harvest_date': farmer_harvest_date,
                'quality': farmer_quality,
                'contact': farmer_contact,
                'organic': farmer_organic,
                'notes': farmer_notes,
                'registration_date': datetime.now()
            }
            
            success = components['demand_supply_matcher'].register_farmer(farmer_data)
            if success:
                st.success("Supply registered successfully! You will be notified of potential matches.")
                st.rerun()
            else:
                st.error("Failed to register supply. Please try again.")
    
    with tab2:
        st.subheader("Register Your Crop Demand")
        
        col1, col2 = st.columns(2)
        with col1:
            consumer_name = st.text_input("Business/Consumer Name:", key="consumer_name")
            consumer_type = st.selectbox("Type:", ["Distributor", "Retailer", "Processor", "Individual Consumer"], key="consumer_type")
            available_crops_demand = components['apy_loader'].get_available_crops()
            consumer_crop = st.selectbox("Crop needed:", available_crops_demand, key="consumer_crop")
            consumer_quantity = st.number_input("Required quantity (tons):", min_value=0.1, step=0.1, key="consumer_quantity")
        
        with col2:
            consumer_location = st.text_input("Delivery location (City, State):", key="consumer_location")
            consumer_budget = st.number_input("Budget per ton ($):", min_value=0.0, step=10.0, key="consumer_budget")
            consumer_deadline = st.date_input("Required by date:", key="consumer_deadline")
            consumer_contact = st.text_input("Contact information:", key="consumer_contact")
        
        # Preferences
        col1, col2 = st.columns(2)
        with col1:
            preferred_quality = st.multiselect(
                "Acceptable quality grades:",
                ["Premium", "Grade A", "Grade B", "Standard"],
                default=["Premium", "Grade A"],
                key="preferred_quality"
            )
            organic_preference = st.selectbox("Organic preference:", ["Required", "Preferred", "No preference"], key="organic_preference")
        
        with col2:
            max_distance = st.slider("Maximum distance (miles):", 10, 500, 100, key="max_distance")
            flexible_quantity = st.checkbox("Flexible on quantity", key="flexible_quantity")
        
        consumer_notes = st.text_area("Additional requirements:", key="consumer_notes")
        
        if st.button("Register Demand"):
            consumer_data = {
                'name': consumer_name,
                'type': consumer_type,
                'crop': consumer_crop,
                'quantity': consumer_quantity,
                'location': consumer_location,
                'budget': consumer_budget,
                'deadline': consumer_deadline,
                'contact': consumer_contact,
                'preferred_quality': preferred_quality,
                'organic_preference': organic_preference,
                'max_distance': max_distance,
                'flexible_quantity': flexible_quantity,
                'notes': consumer_notes,
                'registration_date': datetime.now()
            }
            
            success = components['demand_supply_matcher'].register_consumer(consumer_data)
            if success:
                st.success("Demand registered successfully! You will be notified of potential matches.")
                st.rerun()
            else:
                st.error("Failed to register demand. Please try again.")
    
    with tab3:
        st.subheader("Current Matches")
        
        # Filter options
        col1, col2, col3 = st.columns(3)
        with col1:
            available_crops_filter = components['apy_loader'].get_available_crops()
            filter_crop = st.selectbox("Filter by crop:", ["All"] + available_crops_filter)
        with col2:
            filter_distance = st.slider("Maximum distance (miles):", 10, 500, 200)
        with col3:
            sort_by = st.selectbox("Sort by:", ["Match Score", "Distance", "Price", "Quantity"])
        
        if st.button("Find Matches"):
            with st.spinner("Finding optimal matches..."):
                # Get matches
                matches = components['demand_supply_matcher'].find_matches(
                    crop_filter=filter_crop if filter_crop != "All" else None,
                    max_distance=filter_distance,
                    sort_by=sort_by.lower().replace(" ", "_")
                )
                
                if matches:
                    st.subheader(f"Found {len(matches)} potential matches")
                    
                    # Display matches in an interactive table
                    matches_df = pd.DataFrame(matches)
                    
                    # Create formatted dataframe
                    formatted_matches = []
                    for match in matches:
                        formatted_matches.append({
                            'Farmer': match['farmer_name'],
                            'Consumer': match['consumer_name'],
                            'Crop': match['crop'],
                            'Quantity Available': f"{match['quantity_available']:.1f} tons",
                            'Quantity Needed': f"{match['quantity_needed']:.1f} tons",
                            'Distance (miles)': f"{match['distance']:.1f}",
                            'Price Match': f"{match['price_compatibility']:.1%}",
                            'Match Score': f"{match['match_score']:.1%}",
                            'Farmer Contact': match['farmer_contact'],
                            'Consumer Contact': match['consumer_contact']
                        })
                    
                    matches_display_df = pd.DataFrame(formatted_matches)
                    st.dataframe(matches_display_df, use_container_width=True)
                    
                    # Map visualization
                    if len(matches) > 0:
                        st.subheader("Geographic Distribution of Matches")
                        map_fig = components['demand_supply_matcher'].create_matches_map(matches)
                        st.plotly_chart(map_fig, use_container_width=True)
                    
                    # Export matches
                    if st.button("Export Matches"):
                        export_data = components['demand_supply_matcher'].export_matches(matches)
                        st.download_button(
                            label="Download Matches CSV",
                            data=export_data,
                            file_name=f"demand_supply_matches_{datetime.now().strftime('%Y%m%d')}.csv",
                            mime="text/csv"
                        )
                else:
                    st.info("No matches found with current filters. Try adjusting the criteria.")
        
        # Summary statistics
        st.subheader("Platform Statistics")
        stats = components['demand_supply_matcher'].get_platform_stats()
        if stats:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Registered Farmers", stats['total_farmers'])
            with col2:
                st.metric("Registered Consumers", stats['total_consumers'])
            with col3:
                st.metric("Successful Matches", stats['successful_matches'])
            with col4:
                st.metric("Total Volume Matched", f"{stats['total_volume']:.1f} tons")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("🌾 **AgriForecaster v1.0**")
st.sidebar.markdown("Powered by AI & Machine Learning")
