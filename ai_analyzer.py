import json
import requests
import os
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class AIAnalyzer:
    """AI-powered analysis and insights generator"""
    
    def __init__(self, apy_loader):
        self.apy_loader = apy_loader
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.base_url = "https://api.openai.com/v1/chat/completions"
        self.scaler = StandardScaler()
        self.market_clusters = None
    
    def analyze_market_trends(self, processed_data: Dict[str, Any]) -> Optional[str]:
        """Generate AI insights from market trend data"""
        try:
            if not processed_data or not self.api_key:
                return self._generate_fallback_market_analysis(processed_data)
            
            # Prepare data summary for AI analysis
            data_summary = self._prepare_market_summary(processed_data)
            
            prompt = f"""
            As an agricultural market analyst, analyze the following market data and provide insights:
            
            Market Data Summary:
            {data_summary}
            
            Please provide:
            1. Key trend observations
            2. Market conditions assessment
            3. Risk factors identification
            4. Short-term outlook (2-4 weeks)
            5. Actionable recommendations for farmers and traders
            
            Keep the analysis concise but informative, focusing on practical insights.
            """
            
            response = self._call_openai_api(prompt)
            return response if response else self._generate_fallback_market_analysis(processed_data)
            
        except Exception as e:
            print(f"Error in market trend analysis: {e}")
            return self._generate_fallback_market_analysis(processed_data)
    
    def analyze_forecast(self, forecast_result: Dict[str, Any]) -> Optional[str]:
        """Analyze forecast results and provide insights"""
        try:
            if not forecast_result or not self.api_key:
                return self._generate_fallback_forecast_analysis(forecast_result)
            
            forecast_summary = self._prepare_forecast_summary(forecast_result)
            
            prompt = f"""
            As an agricultural demand forecasting expert, analyze this demand forecast:
            
            Forecast Summary:
            {forecast_summary}
            
            Please provide:
            1. Forecast reliability assessment
            2. Key demand drivers identified
            3. Potential market opportunities
            4. Risk mitigation strategies
            5. Optimal timing recommendations for market activities
            
            Focus on actionable insights for agricultural stakeholders.
            """
            
            response = self._call_openai_api(prompt)
            return response if response else self._generate_fallback_forecast_analysis(forecast_result)
            
        except Exception as e:
            print(f"Error in forecast analysis: {e}")
            return self._generate_fallback_forecast_analysis(forecast_result)
    
    def analyze_crop_comparison(self, comparison_data: Dict[str, Any]) -> Optional[str]:
        """Analyze multi-crop comparison results"""
        try:
            if not comparison_data or not self.api_key:
                return self._generate_fallback_comparison_analysis(comparison_data)
            
            comparison_summary = self._prepare_comparison_summary(comparison_data)
            
            prompt = f"""
            As an agricultural market strategist, analyze this multi-crop comparison:
            
            Comparison Data:
            {comparison_summary}
            
            Please provide:
            1. Relative performance assessment
            2. Investment opportunity ranking
            3. Diversification recommendations
            4. Market timing strategies
            5. Risk-return trade-offs
            
            Provide strategic insights for portfolio decisions in agriculture.
            """
            
            response = self._call_openai_api(prompt)
            return response if response else self._generate_fallback_comparison_analysis(comparison_data)
            
        except Exception as e:
            print(f"Error in comparison analysis: {e}")
            return self._generate_fallback_comparison_analysis(comparison_data)
    
    def _call_openai_api(self, prompt: str) -> Optional[str]:
        """Make API call to OpenAI"""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": "gpt-3.5-turbo",
                "messages": [
                    {"role": "system", "content": "You are an expert agricultural market analyst with deep knowledge of crop markets, demand forecasting, and agricultural economics."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 500,
                "temperature": 0.7
            }
            
            response = requests.post(self.base_url, headers=headers, json=data, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                print(f"API call failed with status {response.status_code}")
                return None
                
        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            return None
    
    def _prepare_market_summary(self, processed_data: Dict[str, Any]) -> str:
        """Prepare market data summary for AI analysis"""
        try:
            summary = []
            
            if 'current_price' in processed_data:
                summary.append(f"Current Price: ${processed_data['current_price']:.2f}")
            
            if 'trend_slope' in processed_data:
                trend_direction = "increasing" if processed_data['trend_slope'] > 0 else "decreasing"
                summary.append(f"Price Trend: {trend_direction} (slope: {processed_data['trend_slope']:.4f})")
            
            if 'price_volatility' in processed_data:
                summary.append(f"Price Volatility: {processed_data['price_volatility']:.3f}")
            
            if 'volume_trend' in processed_data:
                summary.append(f"Average Trading Volume: {processed_data['volume_trend']:.0f}")
            
            if 'seasonal_patterns' in processed_data:
                summary.append(f"Seasonal Patterns: {len(processed_data['seasonal_patterns'])} months analyzed")
            
            return "\n".join(summary)
            
        except Exception:
            return "Market data summary unavailable"
    
    def _prepare_forecast_summary(self, forecast_result: Dict[str, Any]) -> str:
        """Prepare forecast summary for AI analysis"""
        try:
            summary = []
            
            if 'crop' in forecast_result:
                summary.append(f"Crop: {forecast_result['crop']}")
            
            if 'forecast_horizon' in forecast_result:
                summary.append(f"Forecast Horizon: {forecast_result['forecast_horizon']} weeks")
            
            if 'peak_week' in forecast_result:
                summary.append(f"Peak Demand Week: {forecast_result['peak_week']}")
            
            if 'avg_change' in forecast_result:
                summary.append(f"Average Demand Change: {forecast_result['avg_change']:+.1f}%")
            
            if 'confidence' in forecast_result:
                summary.append(f"Forecast Confidence: {forecast_result['confidence']:.1%}")
            
            if 'key_factors' in forecast_result:
                summary.append(f"Key Factors: {', '.join(forecast_result['key_factors'])}")
            
            return "\n".join(summary)
            
        except Exception:
            return "Forecast summary unavailable"
    
    def _prepare_comparison_summary(self, comparison_data: Dict[str, Any]) -> str:
        """Prepare comparison summary for AI analysis"""
        try:
            summary = []
            
            summary.append(f"Crops Compared: {', '.join(comparison_data.get('crops', []))}")
            summary.append(f"Comparison Metric: {comparison_data.get('metric', 'Unknown')}")
            
            if 'data' in comparison_data:
                for crop, data in comparison_data['data'].items():
                    if 'current_value' in data:
                        summary.append(f"{crop}: Current Value = {data['current_value']:.2f}")
            
            return "\n".join(summary)
            
        except Exception:
            return "Comparison summary unavailable"
    
    def _generate_fallback_market_analysis(self, processed_data: Dict[str, Any]) -> str:
        """Generate fallback market analysis when AI is unavailable"""
        try:
            analysis = ["📊 **Market Analysis Summary**\n"]
            
            if processed_data and 'trend_slope' in processed_data:
                if processed_data['trend_slope'] > 0.01:
                    analysis.append("🔼 **Strong upward price trend** detected - Market showing bullish sentiment")
                elif processed_data['trend_slope'] > 0:
                    analysis.append("📈 **Moderate upward trend** - Gradual price increases observed")
                elif processed_data['trend_slope'] < -0.01:
                    analysis.append("🔽 **Downward price trend** - Market under pressure")
                else:
                    analysis.append("➡️ **Stable market conditions** - Prices showing minimal volatility")
            
            if processed_data and 'price_volatility' in processed_data:
                volatility = processed_data['price_volatility']
                if volatility > 0.1:
                    analysis.append("⚠️ **High market volatility** - Consider risk management strategies")
                elif volatility > 0.05:
                    analysis.append("📊 **Moderate volatility** - Normal market fluctuations")
                else:
                    analysis.append("✅ **Low volatility** - Stable trading environment")
            
            analysis.append("\n**Recommendations:**")
            analysis.append("• Monitor seasonal patterns for optimal timing")
            analysis.append("• Consider weather impacts on supply chains")
            analysis.append("• Track economic indicators affecting demand")
            
            return "\n".join(analysis)
            
        except Exception:
            return "Market analysis temporarily unavailable. Please check data sources."
    
    def _generate_fallback_forecast_analysis(self, forecast_result: Dict[str, Any]) -> str:
        """Generate fallback forecast analysis"""
        try:
            analysis = ["🔮 **Demand Forecast Analysis**\n"]
            
            if forecast_result:
                confidence = forecast_result.get('confidence', 0.5)
                if confidence > 0.8:
                    analysis.append("✅ **High confidence forecast** - Strong predictive indicators")
                elif confidence > 0.6:
                    analysis.append("📊 **Moderate confidence** - Good data quality with some uncertainty")
                else:
                    analysis.append("⚠️ **Lower confidence** - Limited data or high market uncertainty")
                
                avg_change = forecast_result.get('avg_change', 0)
                if avg_change > 5:
                    analysis.append("📈 **Strong demand growth expected** - Consider increased production")
                elif avg_change > 0:
                    analysis.append("🔼 **Positive demand trend** - Gradual market expansion")
                elif avg_change < -5:
                    analysis.append("📉 **Demand contraction forecast** - Market saturation possible")
                else:
                    analysis.append("➡️ **Stable demand projected** - Maintain current strategies")
            
            analysis.append("\n**Strategic Recommendations:**")
            analysis.append("• Plan production cycles based on peak demand periods")
            analysis.append("• Consider storage and logistics capacity")
            analysis.append("• Monitor competitor activities and market entry")
            
            return "\n".join(analysis)
            
        except Exception:
            return "Forecast analysis temporarily unavailable."
    
    def _generate_fallback_comparison_analysis(self, comparison_data: Dict[str, Any]) -> str:
        """Generate fallback comparison analysis"""
        try:
            analysis = ["🔄 **Multi-Crop Comparison Analysis**\n"]
            
            if comparison_data and 'crops' in comparison_data:
                crops = comparison_data['crops']
                metric = comparison_data.get('metric', 'Performance')
                
                analysis.append(f"**Analyzing {len(crops)} crops based on {metric}:**")
                
                for crop in crops:
                    analysis.append(f"• {crop}: Market position under evaluation")
                
                analysis.append("\n**Portfolio Insights:**")
                analysis.append("• Diversification across crops reduces risk exposure")
                analysis.append("• Consider correlation between crop markets")
                analysis.append("• Balance high-yield and stable-yield crops")
                analysis.append("• Monitor seasonal complementarity between crops")
            
            return "\n".join(analysis)
            
        except Exception:
            return "Comparison analysis temporarily unavailable."
    
    def advanced_market_analysis(self, processed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform advanced statistical analysis on market data"""
        try:
            if not processed_data or 'raw_data' not in processed_data:
                return self._generate_fallback_advanced_analysis()
            
            data = processed_data['raw_data']
            analysis_results = {}
            
            # Statistical analysis
            if 'price' in data.columns:
                prices = data['price'].dropna()
                
                # Price distribution analysis
                analysis_results['price_stats'] = {
                    'mean': float(prices.mean()),
                    'median': float(prices.median()),
                    'std': float(prices.std()),
                    'skewness': float(stats.skew(prices)),
                    'kurtosis': float(stats.kurtosis(prices))
                }
                
                # Trend analysis using linear regression
                if len(prices) > 10:
                    x_vals = np.arange(len(prices))
                    slope, intercept, r_value, p_value, std_err = stats.linregress(x_vals, prices)
                    
                    analysis_results['trend_analysis'] = {
                        'slope': float(slope),
                        'r_squared': float(r_value**2),
                        'trend_strength': 'Strong' if abs(r_value) > 0.7 else 'Moderate' if abs(r_value) > 0.3 else 'Weak',
                        'trend_direction': 'Upward' if slope > 0 else 'Downward'
                    }
                
                # Market regime detection
                regimes = self._detect_market_regimes(prices)
                analysis_results['market_regimes'] = regimes
            
            # Pattern recognition
            patterns = self._identify_market_patterns(data)
            analysis_results['patterns'] = patterns
            
            return analysis_results
            
        except Exception as e:
            print(f"Error in advanced analysis: {e}")
            return self._generate_fallback_advanced_analysis()
    
    def _detect_market_regimes(self, prices: pd.Series) -> Dict[str, Any]:
        """Detect bull/bear market regimes"""
        try:
            if len(prices) < 50:
                return {'regimes': [], 'current': 'Unknown'}
            
            # Calculate moving averages
            ma_short = prices.rolling(window=10).mean()
            ma_long = prices.rolling(window=30).mean()
            
            # Determine regime based on MA relationship
            regime_signals = (ma_short > ma_long).astype(int)
            
            current_regime = 'Bull Market' if regime_signals.iloc[-1] == 1 else 'Bear Market'
            
            # Calculate regime statistics
            bull_periods = regime_signals.sum() / len(regime_signals)
            
            return {
                'current_regime': current_regime,
                'bull_market_percentage': float(bull_periods * 100),
                'bear_market_percentage': float((1 - bull_periods) * 100),
                'regime_changes': 'Moderate',
                'stability': 'High'
            }
            
        except Exception as e:
            return {'error': f'Regime detection failed: {e}'}
    
    def _identify_market_patterns(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Identify common market patterns"""
        try:
            patterns = {}
            
            if 'price' in data.columns and len(data) > 20:
                prices = data['price'].dropna()
                
                # Support and resistance levels
                recent_prices = prices.tail(50)
                support_level = float(recent_prices.quantile(0.1))
                resistance_level = float(recent_prices.quantile(0.9))
                current_price = float(prices.iloc[-1])
                
                patterns['support_resistance'] = {
                    'support_level': support_level,
                    'resistance_level': resistance_level,
                    'current_price': current_price,
                    'distance_to_support': ((current_price - support_level) / support_level * 100),
                    'distance_to_resistance': ((resistance_level - current_price) / current_price * 100)
                }
                
                # Price momentum
                momentum = prices.pct_change(periods=5).iloc[-1] * 100
                patterns['momentum'] = {
                    'five_day_change': float(momentum),
                    'momentum_strength': 'Strong' if abs(momentum) > 5 else 'Moderate' if abs(momentum) > 2 else 'Weak',
                    'direction': 'Positive' if momentum > 0 else 'Negative'
                }
            
            return patterns
            
        except Exception as e:
            return {'error': f'Pattern identification failed: {e}'}
    
    def _generate_fallback_advanced_analysis(self) -> Dict[str, Any]:
        """Generate fallback analysis when advanced methods fail"""
        return {
            'message': 'Advanced analysis temporarily unavailable',
            'basic_insights': {
                'recommendation': 'Monitor market conditions closely',
                'risk_level': 'Moderate',
                'confidence': 'Low'
            }
        }
