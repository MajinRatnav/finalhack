import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import json

@dataclass
class DemandItem:
    """Represents a demand requirement"""
    crop: str
    quantity: float
    max_price: float
    priority: float = 1.0
    
@dataclass
class SupplyItem:
    """Represents a supply offering"""
    crop: str
    quantity: float
    min_price: float
    quality: str = 'Standard'
    
@dataclass
class Match:
    """Represents a demand-supply match"""
    crop: str
    quantity: float
    price: float
    demand_satisfied: float
    supply_utilized: float
    total_value: float

class DemandSupplyMatcher:
    """Optimized demand-supply matching system"""
    
    def __init__(self):
        self.matching_algorithms = ['greedy', 'optimal', 'balanced']
        self.quality_multipliers = {
            'Premium': 1.2,
            'Standard': 1.0,
            'Lower': 0.8
        }
    
    def optimize_matching(self, demand_data: Dict[str, Dict], supply_data: Dict[str, Dict]) -> Optional[Dict[str, Any]]:
        """Optimize demand-supply matching using multiple algorithms"""
        try:
            # Convert input data to structured format
            demand_items = self._parse_demand_data(demand_data)
            supply_items = self._parse_supply_data(supply_data)
            
            if not demand_items or not supply_items:
                return self._create_empty_result("Insufficient demand or supply data")
            
            # Try different matching algorithms and select best result
            best_result = None
            best_efficiency = 0
            
            for algorithm in self.matching_algorithms:
                try:
                    result = self._run_matching_algorithm(algorithm, demand_items, supply_items)
                    if result and result.get('efficiency_score', 0) > best_efficiency:
                        best_result = result
                        best_efficiency = result['efficiency_score']
                except Exception as e:
                    print(f"Error in {algorithm} algorithm: {e}")
                    continue
            
            if best_result:
                # Add additional analysis
                best_result['market_analysis'] = self._analyze_market_conditions(demand_items, supply_items)
                best_result['optimization_recommendations'] = self._generate_optimization_recommendations(best_result)
                return best_result
            else:
                return self._create_fallback_result(demand_items, supply_items)
                
        except Exception as e:
            print(f"Error optimizing matching: {e}")
            return None
    
    def _parse_demand_data(self, demand_data: Dict[str, Dict]) -> List[DemandItem]:
        """Parse demand data into structured format"""
        try:
            demand_items = []
            for crop, data in demand_data.items():
                if data.get('quantity', 0) > 0 and data.get('max_price', 0) > 0:
                    # Calculate priority based on price willingness and quantity
                    priority = (data['max_price'] / 100) * (data['quantity'] / 10000)  # Normalized priority
                    
                    demand_items.append(DemandItem(
                        crop=crop,
                        quantity=data['quantity'],
                        max_price=data['max_price'],
                        priority=min(max(priority, 0.1), 2.0)  # Clamp between 0.1 and 2.0
                    ))
            
            return demand_items
        except Exception as e:
            print(f"Error parsing demand data: {e}")
            return []
    
    def _parse_supply_data(self, supply_data: Dict[str, Dict]) -> List[SupplyItem]:
        """Parse supply data into structured format"""
        try:
            supply_items = []
            for crop, data in supply_data.items():
                if data.get('quantity', 0) > 0 and data.get('min_price', 0) >= 0:
                    supply_items.append(SupplyItem(
                        crop=crop,
                        quantity=data['quantity'],
                        min_price=data['min_price'],
                        quality='Standard'  # Default quality, could be enhanced
                    ))
            
            return supply_items
        except Exception as e:
            print(f"Error parsing supply data: {e}")
            return []
    
    def _run_matching_algorithm(self, algorithm: str, demand_items: List[DemandItem], 
                               supply_items: List[SupplyItem]) -> Optional[Dict[str, Any]]:
        """Run specific matching algorithm"""
        try:
            if algorithm == 'greedy':
                return self._greedy_matching(demand_items, supply_items)
            elif algorithm == 'optimal':
                return self._optimal_matching(demand_items, supply_items)
            elif algorithm == 'balanced':
                return self._balanced_matching(demand_items, supply_items)
            else:
                return None
        except Exception as e:
            print(f"Error in {algorithm} matching: {e}")
            return None
    
    def _greedy_matching(self, demand_items: List[DemandItem], supply_items: List[SupplyItem]) -> Dict[str, Any]:
        """Greedy matching algorithm - matches highest priority demands first"""
        try:
            matches = []
            remaining_demand = {item.crop: item for item in demand_items}
            remaining_supply = {item.crop: item for item in supply_items}
            
            # Sort demand by priority (highest first)
            sorted_demand = sorted(demand_items, key=lambda x: x.priority, reverse=True)
            
            for demand in sorted_demand:
                if demand.crop not in remaining_supply:
                    continue
                
                supply = remaining_supply[demand.crop]
                
                # Check if price negotiation is possible
                if demand.max_price >= supply.min_price:
                    # Negotiate price (simple average)
                    agreed_price = (demand.max_price + supply.min_price) / 2
                    
                    # Determine quantity to match
                    match_quantity = min(demand.quantity, supply.quantity)
                    
                    # Create match
                    match = Match(
                        crop=demand.crop,
                        quantity=match_quantity,
                        price=agreed_price,
                        demand_satisfied=match_quantity / demand.quantity,
                        supply_utilized=match_quantity / supply.quantity,
                        total_value=match_quantity * agreed_price
                    )
                    
                    matches.append(match)
                    
                    # Update remaining quantities
                    remaining_demand[demand.crop].quantity -= match_quantity
                    remaining_supply[supply.crop].quantity -= match_quantity
                    
                    # Remove if fully satisfied/utilized
                    if remaining_demand[demand.crop].quantity <= 0:
                        del remaining_demand[demand.crop]
                    if remaining_supply[supply.crop].quantity <= 0:
                        del remaining_supply[supply.crop]
            
            return self._compile_matching_result(matches, demand_items, supply_items, 'Greedy')
            
        except Exception as e:
            print(f"Error in greedy matching: {e}")
            return {}
    
    def _optimal_matching(self, demand_items: List[DemandItem], supply_items: List[SupplyItem]) -> Dict[str, Any]:
        """Optimal matching using price optimization"""
        try:
            matches = []
            
            # Create matching opportunities matrix
            opportunities = []
            for demand in demand_items:
                for supply in supply_items:
                    if (demand.crop == supply.crop and 
                        demand.max_price >= supply.min_price):
                        
                        # Calculate opportunity score
                        price_efficiency = (demand.max_price - supply.min_price) / demand.max_price
                        quantity_fit = min(demand.quantity, supply.quantity) / max(demand.quantity, supply.quantity)
                        opportunity_score = price_efficiency * quantity_fit * demand.priority
                        
                        opportunities.append({
                            'demand': demand,
                            'supply': supply,
                            'score': opportunity_score,
                            'price_spread': demand.max_price - supply.min_price
                        })
            
            # Sort by opportunity score (highest first)
            opportunities.sort(key=lambda x: x['score'], reverse=True)
            
            # Process matches
            used_demand = set()
            used_supply = set()
            
            for opp in opportunities:
                demand = opp['demand']
                supply = opp['supply']
                
                # Skip if already used
                if id(demand) in used_demand or id(supply) in used_supply:
                    continue
                
                # Calculate optimal price
                optimal_price = supply.min_price + (opp['price_spread'] * 0.6)  # 60% of spread to supplier
                
                # Determine quantity
                match_quantity = min(demand.quantity, supply.quantity)
                
                # Create match
                match = Match(
                    crop=demand.crop,
                    quantity=match_quantity,
                    price=optimal_price,
                    demand_satisfied=match_quantity / demand.quantity,
                    supply_utilized=match_quantity / supply.quantity,
                    total_value=match_quantity * optimal_price
                )
                
                matches.append(match)
                
                # Mark as used
                used_demand.add(id(demand))
                used_supply.add(id(supply))
            
            return self._compile_matching_result(matches, demand_items, supply_items, 'Optimal')
            
        except Exception as e:
            print(f"Error in optimal matching: {e}")
            return {}
    
    def _balanced_matching(self, demand_items: List[DemandItem], supply_items: List[SupplyItem]) -> Dict[str, Any]:
        """Balanced matching considering both efficiency and fairness"""
        try:
            matches = []
            
            # Group by crop for balanced allocation
            crops = set(item.crop for item in demand_items + supply_items)
            
            for crop in crops:
                crop_demand = [d for d in demand_items if d.crop == crop]
                crop_supply = [s for s in supply_items if s.crop == crop]
                
                if not crop_demand or not crop_supply:
                    continue
                
                # Sort demand by priority and supply by price
                crop_demand.sort(key=lambda x: x.priority, reverse=True)
                crop_supply.sort(key=lambda x: x.min_price)
                
                # Balanced allocation
                total_demand_qty = sum(d.quantity for d in crop_demand)
                total_supply_qty = sum(s.quantity for s in crop_supply)
                
                allocation_ratio = min(1.0, total_supply_qty / total_demand_qty) if total_demand_qty > 0 else 0
                
                # Match with proportional allocation
                supply_idx = 0
                remaining_supply_qty = crop_supply[supply_idx].quantity if crop_supply else 0
                
                for demand in crop_demand:
                    if supply_idx >= len(crop_supply):
                        break
                    
                    allocated_demand = demand.quantity * allocation_ratio
                    
                    while allocated_demand > 0 and supply_idx < len(crop_supply):
                        supply = crop_supply[supply_idx]
                        
                        if demand.max_price >= supply.min_price:
                            # Fair price calculation
                            fair_price = (demand.max_price + supply.min_price) / 2
                            
                            # Quantity to match
                            match_quantity = min(allocated_demand, remaining_supply_qty)
                            
                            if match_quantity > 0:
                                match = Match(
                                    crop=crop,
                                    quantity=match_quantity,
                                    price=fair_price,
                                    demand_satisfied=match_quantity / demand.quantity,
                                    supply_utilized=match_quantity / supply.quantity,
                                    total_value=match_quantity * fair_price
                                )
                                
                                matches.append(match)
                                
                                allocated_demand -= match_quantity
                                remaining_supply_qty -= match_quantity
                        
                        # Move to next supply if current is exhausted
                        if remaining_supply_qty <= 0:
                            supply_idx += 1
                            remaining_supply_qty = crop_supply[supply_idx].quantity if supply_idx < len(crop_supply) else 0
            
            return self._compile_matching_result(matches, demand_items, supply_items, 'Balanced')
            
        except Exception as e:
            print(f"Error in balanced matching: {e}")
            return {}
    
    def _compile_matching_result(self, matches: List[Match], demand_items: List[DemandItem], 
                               supply_items: List[SupplyItem], algorithm: str) -> Dict[str, Any]:
        """Compile matching results into standardized format"""
        try:
            # Calculate summary metrics
            total_matches = len(matches)
            total_value = sum(match.total_value for match in matches)
            total_quantity_matched = sum(match.quantity for match in matches)
            
            # Calculate efficiency score
            total_demand_value = sum(item.quantity * item.max_price for item in demand_items)
            total_supply_value = sum(item.quantity * item.min_price for item in supply_items)
            
            efficiency_score = 0
            if total_demand_value > 0 and total_supply_value > 0:
                value_efficiency = total_value / min(total_demand_value, total_supply_value)
                quantity_efficiency = total_quantity_matched / sum(item.quantity for item in demand_items)
                efficiency_score = (value_efficiency + quantity_efficiency) / 2
            
            # Create match details for display
            match_details = []
            for match in matches:
                match_details.append({
                    'Crop': match.crop,
                    'Quantity': f"{match.quantity:,.0f}",
                    'Price': f"${match.price:.2f}",
                    'Total Value': f"${match.total_value:,.2f}",
                    'Demand Satisfied': f"{match.demand_satisfied:.1%}",
                    'Supply Utilized': f"{match.supply_utilized:.1%}"
                })
            
            # Identify unmatched items
            unmatched_demand = []
            unmatched_supply = []
            
            matched_crops = set(match.crop for match in matches)
            
            for demand in demand_items:
                if demand.crop not in matched_crops:
                    unmatched_demand.append(f"{demand.crop}: {demand.quantity:,.0f} units at max ${demand.max_price:.2f}")
            
            for supply in supply_items:
                if supply.crop not in matched_crops:
                    unmatched_supply.append(f"{supply.crop}: {supply.quantity:,.0f} units at min ${supply.min_price:.2f}")
            
            return {
                'total_matches': total_matches,
                'total_value': total_value,
                'total_quantity': total_quantity_matched,
                'efficiency_score': efficiency_score,
                'matches': match_details,
                'unmatched_demand': unmatched_demand,
                'unmatched_supply': unmatched_supply,
                'algorithm_used': algorithm,
                'generated_at': datetime.now(),
                'summary_stats': {
                    'avg_price': total_value / total_quantity_matched if total_quantity_matched > 0 else 0,
                    'price_spread_savings': self._calculate_price_savings(matches, demand_items, supply_items),
                    'market_clearing_rate': len(matched_crops) / len(set(item.crop for item in demand_items + supply_items))
                }
            }
            
        except Exception as e:
            print(f"Error compiling matching result: {e}")
            return {}
    
    def _calculate_price_savings(self, matches: List[Match], demand_items: List[DemandItem], 
                               supply_items: List[SupplyItem]) -> float:
        """Calculate total price savings from optimal matching"""
        try:
            total_savings = 0
            
            for match in matches:
                # Find original demand and supply prices
                demand_price = next((d.max_price for d in demand_items if d.crop == match.crop), match.price)
                supply_price = next((s.min_price for s in supply_items if s.crop == match.crop), match.price)
                
                # Calculate savings (difference between what could have been paid and what was actually paid)
                potential_payment = match.quantity * demand_price
                actual_payment = match.total_value
                savings = potential_payment - actual_payment
                
                total_savings += savings
            
            return max(0, total_savings)
            
        except Exception as e:
            print(f"Error calculating price savings: {e}")
            return 0
    
    def _analyze_market_conditions(self, demand_items: List[DemandItem], 
                                 supply_items: List[SupplyItem]) -> Dict[str, Any]:
        """Analyze overall market conditions"""
        try:
            analysis = {}
            
            # Demand analysis
            total_demand_qty = sum(item.quantity for item in demand_items)
            avg_demand_price = np.mean([item.max_price for item in demand_items]) if demand_items else 0
            
            # Supply analysis
            total_supply_qty = sum(item.quantity for item in supply_items)
            avg_supply_price = np.mean([item.min_price for item in supply_items]) if supply_items else 0
            
            # Market balance
            supply_demand_ratio = total_supply_qty / total_demand_qty if total_demand_qty > 0 else 0
            
            # Price analysis
            price_spread = avg_demand_price - avg_supply_price
            
            analysis = {
                'market_balance': 'Oversupply' if supply_demand_ratio > 1.2 else 'Undersupply' if supply_demand_ratio < 0.8 else 'Balanced',
                'supply_demand_ratio': supply_demand_ratio,
                'average_price_spread': price_spread,
                'total_market_value': total_demand_qty * avg_demand_price,
                'liquidity_score': min(1.0, len(demand_items) * len(supply_items) / 100),  # Normalized liquidity
                'price_efficiency': 1 - (price_spread / avg_demand_price) if avg_demand_price > 0 else 0
            }
            
            return analysis
            
        except Exception as e:
            print(f"Error analyzing market conditions: {e}")
            return {}
    
    def _generate_optimization_recommendations(self, matching_result: Dict[str, Any]) -> List[str]:
        """Generate recommendations for optimization"""
        try:
            recommendations = []
            
            efficiency_score = matching_result.get('efficiency_score', 0)
            unmatched_demand = matching_result.get('unmatched_demand', [])
            unmatched_supply = matching_result.get('unmatched_supply', [])
            
            # Efficiency recommendations
            if efficiency_score < 0.6:
                recommendations.append("Consider more flexible pricing to improve matching efficiency")
            elif efficiency_score > 0.9:
                recommendations.append("Excellent matching efficiency achieved")
            
            # Unmatched items recommendations
            if unmatched_demand:
                recommendations.append(f"Seek additional suppliers for {len(unmatched_demand)} unmatched demand items")
            
            if unmatched_supply:
                recommendations.append(f"Explore new markets for {len(unmatched_supply)} unmatched supply items")
            
            # Market-specific recommendations
            market_analysis = matching_result.get('market_analysis', {})
            market_balance = market_analysis.get('market_balance', 'Unknown')
            
            if market_balance == 'Oversupply':
                recommendations.append("Market shows oversupply - buyers have negotiating advantage")
            elif market_balance == 'Undersupply':
                recommendations.append("Market shows undersupply - sellers have pricing power")
            else:
                recommendations.append("Market appears balanced - fair pricing expected")
            
            # General recommendations
            recommendations.append("Consider long-term contracts for stable supply-demand relationships")
            recommendations.append("Monitor seasonal patterns for optimal timing")
            
            return recommendations
            
        except Exception as e:
            print(f"Error generating optimization recommendations: {e}")
            return ["Unable to generate specific recommendations"]
    
    def _create_empty_result(self, message: str) -> Dict[str, Any]:
        """Create empty result with error message"""
        return {
            'total_matches': 0,
            'total_value': 0,
            'efficiency_score': 0,
            'matches': [],
            'unmatched_demand': [],
            'unmatched_supply': [],
            'error_message': message,
            'generated_at': datetime.now()
        }
    
    def _create_fallback_result(self, demand_items: List[DemandItem], supply_items: List[SupplyItem]) -> Dict[str, Any]:
        """Create fallback result when optimization fails"""
        try:
            # Simple direct matching as fallback
            matches = []
            for demand in demand_items:
                for supply in supply_items:
                    if demand.crop == supply.crop and demand.max_price >= supply.min_price:
                        match_quantity = min(demand.quantity, supply.quantity)
                        avg_price = (demand.max_price + supply.min_price) / 2
                        
                        matches.append({
                            'Crop': demand.crop,
                            'Quantity': f"{match_quantity:,.0f}",
                            'Price': f"${avg_price:.2f}",
                            'Total Value': f"${match_quantity * avg_price:,.2f}",
                            'Demand Satisfied': f"{match_quantity / demand.quantity:.1%}",
                            'Supply Utilized': f"{match_quantity / supply.quantity:.1%}"
                        })
                        break  # One match per demand item in fallback
            
            total_value = sum(float(match['Total Value'].replace('$', '').replace(',', '')) for match in matches)
            
            return {
                'total_matches': len(matches),
                'total_value': total_value,
                'efficiency_score': 0.5,  # Moderate efficiency for fallback
                'matches': matches,
                'unmatched_demand': [],
                'unmatched_supply': [],
                'algorithm_used': 'Fallback Simple Matching',
                'generated_at': datetime.now()
            }
            
        except Exception as e:
            print(f"Error in fallback result: {e}")
            return self._create_empty_result("Fallback matching failed")
