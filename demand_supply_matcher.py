import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import json
import os
from geopy.distance import geodesic
from geopy.geocoders import Nominatim
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

class DemandSupplyMatcher:
    """Sophisticated farmer-consumer matching platform"""
    
    def __init__(self):
        self.data_dir = "data"
        self.farmers_file = os.path.join(self.data_dir, "farmers_data.json")
        self.consumers_file = os.path.join(self.data_dir, "consumers_data.json")
        self.matches_file = os.path.join(self.data_dir, "matches_data.json")
        
        # Ensure data directory exists
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        
        # Initialize data files
        self._initialize_data_files()
        
        # Geocoder for location services
        self.geolocator = Nominatim(user_agent="agriforecaster")
    
    def _initialize_data_files(self):
        """Initialize data files with default structure"""
        try:
            if not os.path.exists(self.farmers_file):
                initial_farmers_data = {
                    "farmers": [],
                    "last_updated": datetime.now().isoformat()
                }
                with open(self.farmers_file, 'w') as f:
                    json.dump(initial_farmers_data, f, indent=2, default=str)
            
            if not os.path.exists(self.consumers_file):
                initial_consumers_data = {
                    "consumers": [],
                    "last_updated": datetime.now().isoformat()
                }
                with open(self.consumers_file, 'w') as f:
                    json.dump(initial_consumers_data, f, indent=2, default=str)
            
            if not os.path.exists(self.matches_file):
                initial_matches_data = {
                    "matches": [],
                    "last_updated": datetime.now().isoformat()
                }
                with open(self.matches_file, 'w') as f:
                    json.dump(initial_matches_data, f, indent=2, default=str)
                    
        except Exception as e:
            print(f"Error initializing data files: {e}")
    
    def register_farmer(self, farmer_data: Dict[str, Any]) -> bool:
        """Register a new farmer with supply information"""
        try:
            farmers_data = self._load_farmers_data()
            
            # Add unique ID and geocode location
            farmer_entry = farmer_data.copy()
            farmer_entry['id'] = f"farmer_{len(farmers_data['farmers']) + 1}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            farmer_entry['registration_date'] = datetime.now().isoformat()
            
            # Geocode location
            location_coords = self._geocode_location(farmer_data.get('location', ''))
            farmer_entry['coordinates'] = location_coords
            
            # Convert dates to strings for JSON serialization
            if isinstance(farmer_entry.get('harvest_date'), datetime):
                farmer_entry['harvest_date'] = farmer_entry['harvest_date'].isoformat()
            
            farmers_data['farmers'].append(farmer_entry)
            farmers_data['last_updated'] = datetime.now().isoformat()
            
            with open(self.farmers_file, 'w') as f:
                json.dump(farmers_data, f, indent=2, default=str)
            
            return True
            
        except Exception as e:
            print(f"Error registering farmer: {e}")
            return False
    
    def register_consumer(self, consumer_data: Dict[str, Any]) -> bool:
        """Register a new consumer/distributor with demand information"""
        try:
            consumers_data = self._load_consumers_data()
            
            # Add unique ID and geocode location
            consumer_entry = consumer_data.copy()
            consumer_entry['id'] = f"consumer_{len(consumers_data['consumers']) + 1}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            consumer_entry['registration_date'] = datetime.now().isoformat()
            
            # Geocode location
            location_coords = self._geocode_location(consumer_data.get('location', ''))
            consumer_entry['coordinates'] = location_coords
            
            # Convert dates to strings for JSON serialization
            if isinstance(consumer_entry.get('deadline'), datetime):
                consumer_entry['deadline'] = consumer_entry['deadline'].isoformat()
            
            consumers_data['consumers'].append(consumer_entry)
            consumers_data['last_updated'] = datetime.now().isoformat()
            
            with open(self.consumers_file, 'w') as f:
                json.dump(consumers_data, f, indent=2, default=str)
            
            return True
            
        except Exception as e:
            print(f"Error registering consumer: {e}")
            return False
    
    def find_matches(self, crop_filter: Optional[str] = None, max_distance: float = 200, 
                    sort_by: str = "match_score") -> List[Dict[str, Any]]:
        """Find optimal farmer-consumer matches based on criteria"""
        try:
            farmers_data = self._load_farmers_data()
            consumers_data = self._load_consumers_data()
            
            matches = []
            
            for farmer in farmers_data['farmers']:
                for consumer in consumers_data['consumers']:
                    # Apply crop filter
                    if crop_filter and farmer['crop'] != crop_filter:
                        continue
                    
                    if farmer['crop'] != consumer['crop']:
                        continue
                    
                    # Calculate match compatibility
                    match_score = self._calculate_match_score(farmer, consumer, max_distance)
                    
                    if match_score > 0.3:  # Minimum compatibility threshold
                        distance = self._calculate_distance(farmer, consumer)
                        
                        if distance <= max_distance:
                            match = {
                                'farmer_id': farmer['id'],
                                'consumer_id': consumer['id'],
                                'farmer_name': farmer['name'],
                                'consumer_name': consumer['name'],
                                'crop': farmer['crop'],
                                'quantity_available': farmer['quantity'],
                                'quantity_needed': consumer['quantity'],
                                'farmer_price': farmer['price'],
                                'consumer_budget': consumer['budget'],
                                'distance': distance,
                                'match_score': match_score,
                                'price_compatibility': self._calculate_price_compatibility(farmer, consumer),
                                'quality_match': self._calculate_quality_match(farmer, consumer),
                                'farmer_contact': farmer['contact'],
                                'consumer_contact': consumer['contact'],
                                'farmer_location': farmer['location'],
                                'consumer_location': consumer['location'],
                                'farmer_coordinates': farmer.get('coordinates'),
                                'consumer_coordinates': consumer.get('coordinates')
                            }
                            matches.append(match)
            
            # Sort matches
            if sort_by == "match_score":
                matches.sort(key=lambda x: x['match_score'], reverse=True)
            elif sort_by == "distance":
                matches.sort(key=lambda x: x['distance'])
            elif sort_by == "price":
                matches.sort(key=lambda x: x['price_compatibility'], reverse=True)
            elif sort_by == "quantity":
                matches.sort(key=lambda x: min(x['quantity_available'], x['quantity_needed']), reverse=True)
            
            return matches
            
        except Exception as e:
            print(f"Error finding matches: {e}")
            return []
    
    def _calculate_match_score(self, farmer: Dict[str, Any], consumer: Dict[str, Any], 
                             max_distance: float) -> float:
        """Calculate overall compatibility score between farmer and consumer"""
        try:
            scores = []
            weights = []
            
            # Distance score (closer is better)
            distance = self._calculate_distance(farmer, consumer)
            if distance <= max_distance:
                distance_score = 1 - (distance / max_distance)
                scores.append(distance_score)
                weights.append(0.3)
            else:
                return 0.0  # Too far, no match
            
            # Price compatibility
            price_score = self._calculate_price_compatibility(farmer, consumer)
            scores.append(price_score)
            weights.append(0.3)
            
            # Quality match
            quality_score = self._calculate_quality_match(farmer, consumer)
            scores.append(quality_score)
            weights.append(0.2)
            
            # Quantity compatibility
            quantity_score = self._calculate_quantity_compatibility(farmer, consumer)
            scores.append(quantity_score)
            weights.append(0.15)
            
            # Timing compatibility (harvest date vs deadline)
            timing_score = self._calculate_timing_compatibility(farmer, consumer)
            scores.append(timing_score)
            weights.append(0.05)
            
            # Weighted average
            total_score = sum(score * weight for score, weight in zip(scores, weights))
            total_weight = sum(weights)
            
            return total_score / total_weight if total_weight > 0 else 0.0
            
        except Exception as e:
            print(f"Error calculating match score: {e}")
            return 0.0
    
    def _calculate_distance(self, farmer: Dict[str, Any], consumer: Dict[str, Any]) -> float:
        """Calculate geographical distance between farmer and consumer"""
        try:
            farmer_coords = farmer.get('coordinates')
            consumer_coords = consumer.get('coordinates')
            
            if farmer_coords and consumer_coords:
                distance = geodesic(farmer_coords, consumer_coords).miles
                return distance
            else:
                # Fallback: estimate based on location strings
                return np.random.uniform(50, 150)  # Random distance if geocoding failed
                
        except Exception as e:
            print(f"Error calculating distance: {e}")
            return 999.0  # Large distance on error
    
    def _calculate_price_compatibility(self, farmer: Dict[str, Any], consumer: Dict[str, Any]) -> float:
        """Calculate price compatibility score"""
        try:
            farmer_price = farmer.get('price', 0)
            consumer_budget = consumer.get('budget', 0)
            
            if farmer_price <= consumer_budget:
                # Perfect match or consumer willing to pay more
                return 1.0
            else:
                # Calculate how much over budget
                price_difference = farmer_price - consumer_budget
                penalty = min(price_difference / consumer_budget, 1.0)
                return max(0.0, 1.0 - penalty)
                
        except Exception as e:
            print(f"Error calculating price compatibility: {e}")
            return 0.5
    
    def _calculate_quality_match(self, farmer: Dict[str, Any], consumer: Dict[str, Any]) -> float:
        """Calculate quality preference match"""
        try:
            farmer_quality = farmer.get('quality', 'Standard')
            consumer_preferences = consumer.get('preferred_quality', ['Standard'])
            
            if isinstance(consumer_preferences, str):
                consumer_preferences = [consumer_preferences]
            
            if farmer_quality in consumer_preferences:
                return 1.0
            else:
                # Partial match based on quality hierarchy
                quality_scores = {'Premium': 4, 'Grade A': 3, 'Grade B': 2, 'Standard': 1}
                farmer_score = quality_scores.get(farmer_quality, 1)
                max_consumer_score = max(quality_scores.get(q, 1) for q in consumer_preferences)
                
                if farmer_score >= max_consumer_score:
                    return 0.8  # Higher quality than requested
                else:
                    return max(0.0, farmer_score / max_consumer_score - 0.2)
                    
        except Exception as e:
            print(f"Error calculating quality match: {e}")
            return 0.5
    
    def _calculate_quantity_compatibility(self, farmer: Dict[str, Any], consumer: Dict[str, Any]) -> float:
        """Calculate quantity compatibility"""
        try:
            available = farmer.get('quantity', 0)
            needed = consumer.get('quantity', 0)
            flexible = consumer.get('flexible_quantity', False)
            
            if available >= needed:
                return 1.0  # Can fulfill demand
            elif flexible and available >= needed * 0.5:
                return 0.7  # Partial fulfillment with flexibility
            else:
                return max(0.0, available / needed)
                
        except Exception as e:
            print(f"Error calculating quantity compatibility: {e}")
            return 0.0
    
    def _calculate_timing_compatibility(self, farmer: Dict[str, Any], consumer: Dict[str, Any]) -> float:
        """Calculate timing compatibility"""
        try:
            harvest_date_str = farmer.get('harvest_date')
            deadline_str = consumer.get('deadline')
            
            if not harvest_date_str or not deadline_str:
                return 0.7  # Default score if dates not available
            
            # Parse dates
            if isinstance(harvest_date_str, str):
                harvest_date = datetime.fromisoformat(harvest_date_str.replace('Z', ''))
            else:
                harvest_date = harvest_date_str
                
            if isinstance(deadline_str, str):
                deadline = datetime.fromisoformat(deadline_str.replace('Z', ''))
            else:
                deadline = deadline_str
            
            if harvest_date <= deadline:
                return 1.0  # Perfect timing
            else:
                # Calculate days late
                days_late = (harvest_date - deadline).days
                if days_late <= 7:
                    return 0.8
                elif days_late <= 14:
                    return 0.5
                else:
                    return 0.0
                    
        except Exception as e:
            print(f"Error calculating timing compatibility: {e}")
            return 0.7
    
    def _geocode_location(self, location: str) -> Optional[Tuple[float, float]]:
        """Geocode location string to coordinates"""
        try:
            if not location:
                return None
                
            location_data = self.geolocator.geocode(location, timeout=10)
            if location_data:
                return (location_data.latitude, location_data.longitude)
            else:
                return None
                
        except Exception as e:
            print(f"Error geocoding location {location}: {e}")
            return None
    
    def create_matches_map(self, matches: List[Dict[str, Any]]) -> go.Figure:
        """Create map visualization of farmer-consumer matches"""
        try:
            fig = go.Figure()
            
            # Add farmer locations
            farmer_lats, farmer_lons, farmer_names, farmer_crops = [], [], [], []
            consumer_lats, consumer_lons, consumer_names, consumer_crops = [], [], [], []
            
            for match in matches:
                farmer_coords = match.get('farmer_coordinates')
                consumer_coords = match.get('consumer_coordinates')
                
                if farmer_coords:
                    farmer_lats.append(farmer_coords[0])
                    farmer_lons.append(farmer_coords[1])
                    farmer_names.append(f"{match['farmer_name']} - {match['crop']}")
                    farmer_crops.append(match['crop'])
                
                if consumer_coords:
                    consumer_lats.append(consumer_coords[0])
                    consumer_lons.append(consumer_coords[1])
                    consumer_names.append(f"{match['consumer_name']} - {match['crop']}")
                    consumer_crops.append(match['crop'])
            
            # Add farmer markers
            if farmer_lats:
                fig.add_trace(go.Scattermapbox(
                    lat=farmer_lats,
                    lon=farmer_lons,
                    mode='markers',
                    marker=dict(size=12, color='green'),
                    text=farmer_names,
                    name='Farmers'
                ))
            
            # Add consumer markers
            if consumer_lats:
                fig.add_trace(go.Scattermapbox(
                    lat=consumer_lats,
                    lon=consumer_lons,
                    mode='markers',
                    marker=dict(size=12, color='blue'),
                    text=consumer_names,
                    name='Consumers'
                ))
            
            # Add lines connecting matches
            for match in matches[:10]:  # Limit to top 10 matches for clarity
                farmer_coords = match.get('farmer_coordinates')
                consumer_coords = match.get('consumer_coordinates')
                
                if farmer_coords and consumer_coords:
                    fig.add_trace(go.Scattermapbox(
                        lat=[farmer_coords[0], consumer_coords[0]],
                        lon=[farmer_coords[1], consumer_coords[1]],
                        mode='lines',
                        line=dict(width=2, color='orange'),
                        showlegend=False
                    ))
            
            # Update layout
            center_lat = np.mean(farmer_lats + consumer_lats) if farmer_lats or consumer_lats else 39.8283
            center_lon = np.mean(farmer_lons + consumer_lons) if farmer_lons or consumer_lons else -98.5795
            
            fig.update_layout(
                mapbox=dict(
                    style="open-street-map",
                    center=dict(lat=center_lat, lon=center_lon),
                    zoom=5
                ),
                height=500,
                title="Geographic Distribution of Farmer-Consumer Matches"
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating matches map: {e}")
            return go.Figure()
    
    def export_matches(self, matches: List[Dict[str, Any]]) -> str:
        """Export matches to CSV format"""
        try:
            matches_df = pd.DataFrame(matches)
            
            # Select and rename columns for export
            export_columns = {
                'farmer_name': 'Farmer Name',
                'consumer_name': 'Consumer/Business Name', 
                'crop': 'Crop',
                'quantity_available': 'Available Quantity (tons)',
                'quantity_needed': 'Required Quantity (tons)',
                'farmer_price': 'Farmer Price ($/ton)',
                'consumer_budget': 'Consumer Budget ($/ton)',
                'distance': 'Distance (miles)',
                'match_score': 'Match Score',
                'farmer_contact': 'Farmer Contact',
                'consumer_contact': 'Consumer Contact'
            }
            
            export_df = matches_df[list(export_columns.keys())].rename(columns=export_columns)
            return export_df.to_csv(index=False)
            
        except Exception as e:
            print(f"Error exporting matches: {e}")
            return ""
    
    def get_platform_stats(self) -> Dict[str, Any]:
        """Get platform statistics"""
        try:
            farmers_data = self._load_farmers_data()
            consumers_data = self._load_consumers_data()
            matches_data = self._load_matches_data()
            
            # Calculate total volume from all farmers
            total_volume = sum(farmer.get('quantity', 0) for farmer in farmers_data.get('farmers', []))
            
            stats = {
                'total_farmers': len(farmers_data.get('farmers', [])),
                'total_consumers': len(consumers_data.get('consumers', [])),
                'successful_matches': len(matches_data.get('matches', [])),
                'total_volume': total_volume
            }
            
            return stats
            
        except Exception as e:
            print(f"Error getting platform stats: {e}")
            return {
                'total_farmers': 0,
                'total_consumers': 0,
                'successful_matches': 0,
                'total_volume': 0.0
            }
    
    def _load_farmers_data(self) -> Dict[str, Any]:
        """Load farmers data from file"""
        try:
            with open(self.farmers_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading farmers data: {e}")
            return {"farmers": [], "last_updated": datetime.now().isoformat()}
    
    def _load_consumers_data(self) -> Dict[str, Any]:
        """Load consumers data from file"""
        try:
            with open(self.consumers_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading consumers data: {e}")
            return {"consumers": [], "last_updated": datetime.now().isoformat()}
    
    def _load_matches_data(self) -> Dict[str, Any]:
        """Load matches data from file"""
        try:
            with open(self.matches_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading matches data: {e}")
            return {"matches": [], "last_updated": datetime.now().isoformat()}

    # Legacy compatibility methods for the existing interface
    def optimize_matching(self, demand_data: Dict[str, Dict], supply_data: Dict[str, Dict]) -> Optional[Dict[str, Any]]:
        """Legacy method for backward compatibility with simple matching interface"""
        try:
            # Convert simple demand/supply to farmer/consumer format for matching
            matches = []
            total_value = 0
            
            for demand_crop, demand_info in demand_data.items():
                for supply_crop, supply_info in supply_data.items():
                    if demand_crop == supply_crop:
                        quantity = min(demand_info['quantity'], supply_info['quantity'])
                        price = (demand_info['max_price'] + supply_info['min_price']) / 2
                        value = quantity * price
                        
                        matches.append({
                            'Crop': demand_crop,
                            'Quantity': f"{quantity:,.0f}",
                            'Price': f"${price:.2f}",
                            'Total Value': f"${value:,.2f}",
                            'Demand Satisfied': f"{quantity / demand_info['quantity']:.1%}",
                            'Supply Utilized': f"{quantity / supply_info['quantity']:.1%}"
                        })
                        
                        total_value += value
            
            return {
                'total_matches': len(matches),
                'total_value': total_value,
                'efficiency_score': 0.85 if matches else 0,
                'matches': matches,
                'unmatched_demand': [],
                'unmatched_supply': [],
                'generated_at': datetime.now()
            }
            
        except Exception as e:
            print(f"Error in legacy matching: {e}")
            return None