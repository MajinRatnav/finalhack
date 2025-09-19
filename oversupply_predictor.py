import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from typing import Dict, List, Any, Optional
import json

class OversupplyPredictor:
    """Crop oversupply risk prediction system"""
    
    def __init__(self, apy_loader):
        self.apy_loader = apy_loader
        self.prediction_models = {}
        self.risk_thresholds = {
            'low': 0.3,
            'medium': 0.6,
            'high': 1.0
        }
    
    def predict_oversupply(self, prediction_params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Predict oversupply risk based on inventory, harvest, and consumption data"""
        try:
            crop = prediction_params['crop']
            horizon_months = prediction_params['horizon_months']
            current_inventory = prediction_params['current_inventory']
            expected_harvest = prediction_params['expected_harvest']
            consumption_rate = prediction_params['consumption_rate']
            
            # Get crop characteristics
            crop_data = self.apy_loader.get_crop_data(crop)
            
            if not crop_data:
                return self._generate_fallback_prediction(prediction_params)
            
            # Calculate supply-demand balance
            supply_demand_analysis = self._analyze_supply_demand_balance(
                current_inventory, expected_harvest, consumption_rate, horizon_months, crop_data
            )
            
            # Calculate risk factors
            risk_factors = self._calculate_risk_factors(prediction_params, crop_data, supply_demand_analysis)
            
            # Generate risk score
            risk_score = self._calculate_overall_risk_score(risk_factors)
            
            # Determine risk level
            risk_level = self._determine_risk_level(risk_score)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(risk_level, risk_factors, prediction_params)
            
            # Create timeline projections
            timeline_projections = self._create_timeline_projections(
                prediction_params, supply_demand_analysis, horizon_months
            )
            
            prediction_result = {
                'crop': crop,
                'prediction_horizon': horizon_months,
                'risk_score': risk_score,
                'risk_level': risk_level,
                'risk_factors': risk_factors,
                'supply_demand_balance': supply_demand_analysis,
                'timeline_projections': timeline_projections,
                'recommendations': recommendations,
                'prediction_confidence': self._calculate_prediction_confidence(prediction_params, crop_data),
                'generated_at': datetime.now(),
                'model_version': '1.0'
            }
            
            return prediction_result
            
        except Exception as e:
            print(f"Error predicting oversupply: {e}")
            return self._generate_fallback_prediction(prediction_params)
    
    def _analyze_supply_demand_balance(self, current_inventory: float, expected_harvest: float, 
                                     consumption_rate: float, horizon_months: int, 
                                     crop_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze supply-demand balance over the prediction horizon"""
        try:
            # Total supply over horizon
            total_supply = current_inventory + expected_harvest
            
            # Total demand over horizon
            total_demand = consumption_rate * horizon_months
            
            # Account for storage losses
            storage_life = crop_data.get('storage_life', 365)  # days
            storage_loss_rate = max(0, (horizon_months * 30 - storage_life) / storage_life * 0.1) if storage_life > 0 else 0
            effective_supply = total_supply * (1 - storage_loss_rate)
            
            # Supply-demand ratio
            supply_demand_ratio = effective_supply / total_demand if total_demand > 0 else float('inf')
            
            # Monthly breakdown
            monthly_balance = []
            remaining_inventory = current_inventory
            
            for month in range(1, horizon_months + 1):
                # Add harvest in appropriate months (simplified - assume harvest in months 1-3)
                if month <= 3:
                    monthly_harvest = expected_harvest / 3
                else:
                    monthly_harvest = 0
                
                # Monthly consumption
                monthly_consumption = consumption_rate
                
                # Monthly storage loss
                monthly_storage_loss = remaining_inventory * (storage_loss_rate / horizon_months)
                
                # Update inventory
                remaining_inventory = remaining_inventory + monthly_harvest - monthly_consumption - monthly_storage_loss
                
                monthly_balance.append({
                    'month': month,
                    'beginning_inventory': remaining_inventory - monthly_harvest + monthly_consumption + monthly_storage_loss,
                    'harvest': monthly_harvest,
                    'consumption': monthly_consumption,
                    'storage_loss': monthly_storage_loss,
                    'ending_inventory': remaining_inventory,
                    'surplus_deficit': remaining_inventory - (consumption_rate * 2)  # 2-month buffer
                })
            
            return {
                'total_supply': total_supply,
                'effective_supply': effective_supply,
                'total_demand': total_demand,
                'supply_demand_ratio': supply_demand_ratio,
                'storage_loss_rate': storage_loss_rate,
                'monthly_balance': monthly_balance,
                'final_inventory': remaining_inventory,
                'oversupply_amount': max(0, effective_supply - total_demand)
            }
            
        except Exception as e:
            print(f"Error analyzing supply-demand balance: {e}")
            return {}
    
    def _calculate_risk_factors(self, prediction_params: Dict[str, Any], 
                              crop_data: Dict[str, Any], 
                              supply_demand_analysis: Dict[str, Any]) -> Dict[str, float]:
        """Calculate individual risk factors contributing to oversupply"""
        try:
            risk_factors = {}
            
            # Supply-demand imbalance risk
            supply_demand_ratio = supply_demand_analysis.get('supply_demand_ratio', 1.0)
            if supply_demand_ratio > 1.5:
                risk_factors['supply_demand_imbalance'] = min(1.0, (supply_demand_ratio - 1.0) / 2.0)
            else:
                risk_factors['supply_demand_imbalance'] = 0.0
            
            # Storage capacity risk
            storage_life = crop_data.get('storage_life', 365)
            horizon_days = prediction_params['horizon_months'] * 30
            if horizon_days > storage_life:
                risk_factors['storage_deterioration'] = min(1.0, (horizon_days - storage_life) / storage_life)
            else:
                risk_factors['storage_deterioration'] = 0.0
            
            # Market saturation risk (based on historical price elasticity)
            price_elasticity = abs(crop_data.get('price_elasticity', -0.5))
            excess_supply_ratio = max(0, supply_demand_analysis.get('oversupply_amount', 0) / 
                                    supply_demand_analysis.get('total_demand', 1))
            risk_factors['market_saturation'] = min(1.0, excess_supply_ratio * price_elasticity)
            
            # Seasonal risk
            seasonality_strength = crop_data.get('seasonality_strength', 0.3)
            # Simplified seasonal risk - higher risk during typical harvest months
            current_month = datetime.now().month
            harvest_months = [8, 9, 10]  # Typical harvest season
            if current_month in harvest_months:
                risk_factors['seasonal_pressure'] = seasonality_strength
            else:
                risk_factors['seasonal_pressure'] = seasonality_strength * 0.3
            
            # Quality degradation risk
            perishability_factor = 1.0 - (storage_life / 1095)  # Normalize to 3 years max
            current_inventory_ratio = (prediction_params['current_inventory'] / 
                                     (prediction_params['consumption_rate'] * 12))  # Months of inventory
            risk_factors['quality_degradation'] = min(1.0, perishability_factor * current_inventory_ratio / 6)
            
            # Economic risk (simplified)
            # Higher risk for crops with low price elasticity (inelastic demand)
            if price_elasticity < 0.3:
                risk_factors['economic_vulnerability'] = 0.7
            elif price_elasticity < 0.6:
                risk_factors['economic_vulnerability'] = 0.4
            else:
                risk_factors['economic_vulnerability'] = 0.2
            
            return risk_factors
            
        except Exception as e:
            print(f"Error calculating risk factors: {e}")
            return {'general_risk': 0.5}
    
    def _calculate_overall_risk_score(self, risk_factors: Dict[str, float]) -> float:
        """Calculate weighted overall risk score"""
        try:
            # Risk factor weights
            weights = {
                'supply_demand_imbalance': 0.30,
                'storage_deterioration': 0.20,
                'market_saturation': 0.25,
                'seasonal_pressure': 0.10,
                'quality_degradation': 0.10,
                'economic_vulnerability': 0.05
            }
            
            # Calculate weighted score
            weighted_score = 0.0
            total_weight = 0.0
            
            for factor, risk_value in risk_factors.items():
                weight = weights.get(factor, 0.1)  # Default weight for unknown factors
                weighted_score += risk_value * weight
                total_weight += weight
            
            # Normalize score
            if total_weight > 0:
                final_score = weighted_score / total_weight
            else:
                final_score = 0.5  # Default middle risk
            
            return min(1.0, max(0.0, final_score))
            
        except Exception as e:
            print(f"Error calculating overall risk score: {e}")
            return 0.5
    
    def _determine_risk_level(self, risk_score: float) -> str:
        """Determine risk level category based on score"""
        if risk_score <= self.risk_thresholds['low']:
            return 'Low'
        elif risk_score <= self.risk_thresholds['medium']:
            return 'Medium'
        else:
            return 'High'
    
    def _generate_recommendations(self, risk_level: str, risk_factors: Dict[str, float], 
                                prediction_params: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations based on risk assessment"""
        try:
            recommendations = []
            
            if risk_level == 'High':
                recommendations.append("🚨 URGENT: Implement immediate surplus reduction strategies")
                recommendations.append("Consider emergency export opportunities or processing alternatives")
                recommendations.append("Negotiate forward contracts to secure demand")
                
                # Specific recommendations based on risk factors
                if risk_factors.get('supply_demand_imbalance', 0) > 0.6:
                    recommendations.append("Reduce planned production for next season by 15-25%")
                
                if risk_factors.get('storage_deterioration', 0) > 0.5:
                    recommendations.append("Prioritize sale of older inventory to minimize storage losses")
                
                if risk_factors.get('market_saturation', 0) > 0.5:
                    recommendations.append("Explore value-added processing to differentiate product")
            
            elif risk_level == 'Medium':
                recommendations.append("⚠️ Monitor market conditions closely")
                recommendations.append("Develop contingency plans for surplus management")
                recommendations.append("Consider price hedging strategies")
                
                if risk_factors.get('seasonal_pressure', 0) > 0.4:
                    recommendations.append("Time market entries to avoid peak supply periods")
                
                if risk_factors.get('quality_degradation', 0) > 0.3:
                    recommendations.append("Invest in improved storage infrastructure")
            
            else:  # Low risk
                recommendations.append("✅ Current supply-demand balance appears healthy")
                recommendations.append("Continue monitoring inventory levels and consumption patterns")
                recommendations.append("Consider modest production increases if demand grows")
            
            # Universal recommendations
            recommendations.append("Diversify customer base to reduce demand concentration risk")
            recommendations.append("Maintain buffer inventory for unexpected demand spikes")
            
            return recommendations
            
        except Exception as e:
            print(f"Error generating recommendations: {e}")
            return ["Unable to generate specific recommendations. Please consult with agricultural specialists."]
    
    def _create_timeline_projections(self, prediction_params: Dict[str, Any], 
                                   supply_demand_analysis: Dict[str, Any], 
                                   horizon_months: int) -> List[Dict[str, Any]]:
        """Create month-by-month timeline projections"""
        try:
            timeline = []
            monthly_balance = supply_demand_analysis.get('monthly_balance', [])
            
            for month_data in monthly_balance:
                month = month_data['month']
                ending_inventory = month_data['ending_inventory']
                surplus_deficit = month_data['surplus_deficit']
                
                # Determine risk level for this month
                if surplus_deficit > ending_inventory * 0.5:
                    month_risk = 'High'
                elif surplus_deficit > ending_inventory * 0.2:
                    month_risk = 'Medium'
                else:
                    month_risk = 'Low'
                
                # Calculate inventory-to-consumption ratio
                consumption_rate = prediction_params['consumption_rate']
                inventory_months = ending_inventory / consumption_rate if consumption_rate > 0 else 0
                
                timeline.append({
                    'month': month,
                    'date': datetime.now() + timedelta(days=month * 30),
                    'projected_inventory': ending_inventory,
                    'surplus_deficit': surplus_deficit,
                    'risk_level': month_risk,
                    'inventory_months': inventory_months,
                    'recommended_action': self._get_monthly_action(month_risk, inventory_months)
                })
            
            return timeline
            
        except Exception as e:
            print(f"Error creating timeline projections: {e}")
            return []
    
    def _get_monthly_action(self, risk_level: str, inventory_months: float) -> str:
        """Get recommended action for a specific month"""
        if risk_level == 'High':
            if inventory_months > 6:
                return "Aggressive selling required"
            else:
                return "Accelerate sales activities"
        elif risk_level == 'Medium':
            return "Monitor closely, prepare contingencies"
        else:
            return "Normal operations"
    
    def _calculate_prediction_confidence(self, prediction_params: Dict[str, Any], 
                                       crop_data: Dict[str, Any]) -> float:
        """Calculate confidence level of the prediction"""
        try:
            confidence_factors = []
            
            # Data quality factor
            if crop_data:
                confidence_factors.append(0.8)  # Good crop data available
            else:
                confidence_factors.append(0.4)  # Limited crop data
            
            # Prediction horizon factor
            horizon_months = prediction_params.get('horizon_months', 6)
            if horizon_months <= 3:
                confidence_factors.append(0.9)
            elif horizon_months <= 6:
                confidence_factors.append(0.7)
            else:
                confidence_factors.append(0.5)
            
            # Input data completeness
            required_params = ['current_inventory', 'expected_harvest', 'consumption_rate']
            completeness = sum(1 for param in required_params if prediction_params.get(param, 0) > 0) / len(required_params)
            confidence_factors.append(completeness)
            
            # Overall confidence
            return float(np.mean(confidence_factors))
            
        except Exception as e:
            print(f"Error calculating prediction confidence: {e}")
            return 0.6
    
    def _generate_fallback_prediction(self, prediction_params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate fallback prediction when main prediction fails"""
        try:
            crop = prediction_params.get('crop', 'Unknown')
            horizon_months = prediction_params.get('horizon_months', 6)
            current_inventory = prediction_params.get('current_inventory', 0)
            consumption_rate = prediction_params.get('consumption_rate', 1000)
            
            # Simple inventory-to-consumption ratio analysis
            months_of_inventory = current_inventory / consumption_rate if consumption_rate > 0 else 0
            
            if months_of_inventory > 12:
                risk_level = 'High'
                risk_score = 0.8
            elif months_of_inventory > 6:
                risk_level = 'Medium'
                risk_score = 0.5
            else:
                risk_level = 'Low'
                risk_score = 0.2
            
            return {
                'crop': crop,
                'prediction_horizon': horizon_months,
                'risk_score': risk_score,
                'risk_level': risk_level,
                'risk_factors': {'inventory_excess': risk_score},
                'supply_demand_balance': {
                    'months_of_inventory': months_of_inventory,
                    'assessment': 'Simplified analysis based on inventory levels'
                },
                'timeline_projections': [],
                'recommendations': [
                    f"Based on {months_of_inventory:.1f} months of inventory",
                    "Consider more detailed market analysis",
                    "Monitor consumption patterns closely"
                ],
                'prediction_confidence': 0.4,
                'generated_at': datetime.now(),
                'model_version': 'Fallback 1.0'
            }
            
        except Exception as e:
            print(f"Error in fallback prediction: {e}")
            return {}
