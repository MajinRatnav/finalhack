import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, List, Optional

class AIAnalyzer:
    """AI-powered analysis for agricultural data"""
    
    def __init__(self, apy_loader):
        self.apy_loader = apy_loader
    
    def analyze_market_trends(self, processed_data: pd.DataFrame) -> Optional[str]:
        """Analyze market trends and provide insights"""
        try:
            if processed_data.empty:
                return "Insufficient data for analysis"
            
            insights = []
            
            # Price trend analysis
            if 'price' in processed_data.columns and len(processed_data) > 1:
                recent_price = processed_data['price'].iloc[-1]
                avg_price = processed_data['price'].mean()
                
                if recent_price > avg_price * 1.1:
                    insights.append("📈 Current prices are significantly above average, indicating strong market demand.")
                elif recent_price < avg_price * 0.9:
                    insights.append("📉 Current prices are below average, suggesting oversupply or weak demand.")
                else:
                    insights.append("📊 Prices are stable and close to historical average.")
            
            # Volatility analysis
            if 'price_volatility' in processed_data.columns:
                avg_volatility = processed_data['price_volatility'].mean()
                if avg_volatility > 50:
                    insights.append("⚠️ High price volatility detected - market conditions are unstable.")
                else:
                    insights.append("✅ Price volatility is moderate - stable market conditions.")
            
            # Seasonal patterns
            current_month = datetime.now().month
            seasonal_insight = self._get_seasonal_insight(current_month)
            if seasonal_insight:
                insights.append(seasonal_insight)
            
            return " ".join(insights) if insights else "No significant trends detected in current data."
            
        except Exception as e:
            print(f"Error in market trend analysis: {e}")
            return "Unable to analyze market trends at this time."
    
    def analyze_forecast(self, forecast_result: Dict[str, Any]) -> Optional[str]:
        """Analyze forecast results and provide insights"""
        try:
            insights = []
            
            confidence = forecast_result.get('confidence', 0.5)
            avg_change = forecast_result.get('avg_change', 0)
            
            # Confidence analysis
            if confidence > 0.8:
                insights.append(f"🎯 High confidence forecast ({confidence:.1%}) - predictions are reliable.")
            elif confidence > 0.6:
                insights.append(f"⚖️ Moderate confidence forecast ({confidence:.1%}) - consider market volatility.")
            else:
                insights.append(f"⚠️ Lower confidence forecast ({confidence:.1%}) - high uncertainty in predictions.")
            
            # Demand change analysis
            if avg_change > 10:
                insights.append("📈 Strong demand growth expected - consider increasing supply.")
            elif avg_change > 5:
                insights.append("📊 Moderate demand increase predicted - stable market conditions.")
            elif avg_change < -10:
                insights.append("📉 Significant demand decline expected - prepare for market challenges.")
            elif avg_change < -5:
                insights.append("⚠️ Demand softening predicted - monitor market closely.")
            else:
                insights.append("📊 Stable demand levels expected - consistent market conditions.")
            
            return " ".join(insights)
            
        except Exception as e:
            print(f"Error in forecast analysis: {e}")
            return "Unable to analyze forecast results."
    
    def analyze_crop_comparison(self, comparison_data: List[Dict[str, Any]]) -> Optional[str]:
        """Analyze crop comparison data"""
        try:
            if not comparison_data:
                return "No comparison data available."
            
            # Find best performing crop
            best_crop = max(comparison_data, key=lambda x: x.get('price_trend', 0) * x.get('market_demand', 0))
            worst_crop = min(comparison_data, key=lambda x: x.get('price_trend', 0) * x.get('market_demand', 0))
            
            insights = []
            insights.append(f"🏆 Best performing: {best_crop['crop']} shows strong market position.")
            insights.append(f"⚠️ Lowest performing: {worst_crop['crop']} may face market challenges.")
            
            # Volatility insights
            high_volatility_crops = [crop for crop in comparison_data if crop.get('volatility', 0) > 0.3]
            if high_volatility_crops:
                crop_names = [crop['crop'] for crop in high_volatility_crops]
                insights.append(f"📊 High volatility crops: {', '.join(crop_names)} - higher risk/reward.")
            
            return " ".join(insights)
            
        except Exception as e:
            print(f"Error in crop comparison analysis: {e}")
            return "Unable to analyze crop comparison."
    
    def _get_seasonal_insight(self, month: int) -> str:
        """Get seasonal insights based on current month"""
        seasonal_patterns = {
            1: "🌨️ Winter season - typically lower demand for fresh produce.",
            2: "🌱 Late winter - prepare for spring planting season.",
            3: "🌸 Spring begins - increased demand for planting supplies.",
            4: "🌿 Early spring - optimal planting conditions for many crops.",
            5: "🌞 Late spring - monitor crop development and weather patterns.",
            6: "☀️ Early summer - peak growing season begins.",
            7: "🌽 Mid summer - harvest season for early crops.",
            8: "🌾 Late summer - major harvest period for grain crops.",
            9: "🍂 Early fall - post-harvest market dynamics.",
            10: "🍁 Fall season - storage and distribution focus.",
            11: "❄️ Late fall - preparation for winter storage.",
            12: "🎄 Winter - year-end market analysis and planning."
        }
        return seasonal_patterns.get(month, "")