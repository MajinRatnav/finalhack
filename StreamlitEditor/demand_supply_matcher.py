import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import io
import csv
import json
import os
from database_manager import DatabaseManager

class DemandSupplyMatcher:
    """Platform for matching farmers with consumers/distributors"""
    
    def __init__(self):
        self.farmers_data = []
        self.consumers_data = []
        self.matches_data = []
        self.geocoder = Nominatim(user_agent="agri_forecaster")
        self.db_manager = DatabaseManager()
        
        # Create data storage directory
        os.makedirs("data", exist_ok=True)
        
        # Load existing data
        self._load_data()
    
    def _load_data(self):
        """Load existing farmers and consumers data"""
        try:
            farmers_file = "data/farmers_data.json"
            consumers_file = "data/consumers_data.json"
            matches_file = "data/matches_data.json"
            
            if os.path.exists(farmers_file):
                with open(farmers_file, 'r') as f:
                    self.farmers_data = json.load(f)
            
            if os.path.exists(consumers_file):
                with open(consumers_file, 'r') as f:
                    self.consumers_data = json.load(f)
            
            if os.path.exists(matches_file):
                with open(matches_file, 'r') as f:
                    self.matches_data = json.load(f)
                    
        except Exception as e:
            print(f"Error loading data: {e}")
            # Initialize with sample data if loading fails
            self._initialize_sample_data()
    
    def _save_data(self):
        """Save current data to files"""
        try:
            farmers_file = "data/farmers_data.json"
            consumers_file = "data/consumers_data.json"
            matches_file = "data/matches_data.json"
            
            with open(farmers_file, 'w') as f:
                json.dump(self.farmers_data, f, default=str, indent=2)
            
            with open(consumers_file, 'w') as f:
                json.dump(self.consumers_data, f, default=str, indent=2)
            
            with open(matches_file, 'w') as f:
                json.dump(self.matches_data, f, default=str, indent=2)
                
        except Exception as e:
            print(f"Error saving data: {e}")
    
    def _initialize_sample_data(self):
        """Initialize with sample data for demonstration"""
        # Sample farmers
        self.farmers_data = [
            {
                'id': 1,
                'name': 'Green Valley Farm',
                'crop': 'Rice',
                'quantity': 50.0,
                'price': 450.0,
                'location': 'Sacramento, CA',
                'coordinates': (38.5816, -121.4944),
                'harvest_date': '2024-10-15',
                'quality': 'Premium',
                'contact': 'john@greenvalley.com',
                'organic': True,
                'notes': 'Organic certified, available for pickup',
                'registration_date': '2024-09-01'
            },
            {
                'id': 2,
                'name': 'Midwest Grain Co',
                'crop': 'Wheat',
                'quantity': 100.0,
                'price': 380.0,
                'location': 'Kansas City, MO',
                'coordinates': (39.0997, -94.5786),
                'harvest_date': '2024-11-01',
                'quality': 'Grade A',
                'contact': 'sales@midwestgrain.com',
                'organic': False,
                'notes': 'Bulk quantities available',
                'registration_date': '2024-08-15'
            }
        ]
        
        # Sample consumers
        self.consumers_data = [
            {
                'id': 1,
                'name': 'Bay Area Distributors',
                'type': 'Distributor',
                'crop': 'Rice',
                'quantity': 40.0,
                'location': 'San Francisco, CA',
                'coordinates': (37.7749, -122.4194),
                'budget': 500.0,
                'deadline': '2024-11-30',
                'contact': 'procurement@baydist.com',
                'preferred_quality': ['Premium', 'Grade A'],
                'organic_preference': 'Preferred',
                'max_distance': 200,
                'flexible_quantity': True,
                'notes': 'Regular customer, payment within 30 days',
                'registration_date': '2024-09-10'
            }
        ]
    
    def register_farmer(self, farmer_data: Dict[str, Any]) -> bool:
        """Register a new farmer supply"""
        try:
            # Get coordinates for location
            coordinates = self._get_coordinates(farmer_data['location'])
            
            # Prepare farmer record with coordinates
            farmer_record = farmer_data.copy()
            farmer_record['coordinates'] = coordinates
            
            # Save to database if available
            if self.db_manager.engine:
                success = self.db_manager.save_farmer_data(farmer_record)
                if success:
                    # Also update local cache
                    self.farmers_data = self.db_manager.get_farmers_data()
                    return True
            
            # Fallback to file storage
            farmer_id = len(self.farmers_data) + 1
            farmer_record.update({
                'id': farmer_id,
                'harvest_date': farmer_data['harvest_date'].strftime('%Y-%m-%d'),
                'registration_date': farmer_data['registration_date'].strftime('%Y-%m-%d')
            })
            
            self.farmers_data.append(farmer_record)
            self._save_data()
            
            return True
            
        except Exception as e:
            print(f"Error registering farmer: {e}")
            return False
    
    def register_consumer(self, consumer_data: Dict[str, Any]) -> bool:
        """Register a new consumer demand"""
        try:
            # Get coordinates for location
            coordinates = self._get_coordinates(consumer_data['location'])
            
            # Prepare consumer record with coordinates
            consumer_record = consumer_data.copy()
            consumer_record['coordinates'] = coordinates
            
            # Save to database if available
            if self.db_manager.engine:
                success = self.db_manager.save_consumer_data(consumer_record)
                if success:
                    # Also update local cache
                    self.consumers_data = self.db_manager.get_consumers_data()
                    return True
            
            # Fallback to file storage
            consumer_id = len(self.consumers_data) + 1
            consumer_record.update({
                'id': consumer_id,
                'deadline': consumer_data['deadline'].strftime('%Y-%m-%d'),
                'registration_date': consumer_data['registration_date'].strftime('%Y-%m-%d')
            })
            
            self.consumers_data.append(consumer_record)
            self._save_data()
            
            return True
            
        except Exception as e:
            print(f"Error registering consumer: {e}")
            return False
    
    def _get_coordinates(self, location: str) -> Tuple[float, float]:
        """Get latitude and longitude for a location"""
        try:
            location_data = self.geocoder.geocode(location, timeout=10)
            if location_data:
                return (float(location_data.latitude), float(location_data.longitude))
            else:
                # Return default coordinates (center of US) if geocoding fails
                return (39.8283, -98.5795)
        except Exception as e:
            print(f"Geocoding error for {location}: {e}")
            # Return default coordinates
            return (39.8283, -98.5795)
    
    def find_matches(self, crop_filter: Optional[str] = None, 
                    max_distance: float = 200, 
                    sort_by: str = "match_score") -> List[Dict[str, Any]]:
        """Find optimal matches between farmers and consumers"""
        try:
            matches = []
            
            for consumer in self.consumers_data:
                # Filter by crop if specified
                if crop_filter and consumer['crop'] != crop_filter:
                    continue
                
                for farmer in self.farmers_data:
                    # Check crop compatibility
                    if farmer['crop'] != consumer['crop']:
                        continue
                    
                    # Calculate distance
                    distance = self._calculate_distance(
                        farmer['coordinates'], 
                        consumer['coordinates']
                    )
                    
                    # Check distance constraint
                    if distance > max_distance:
                        continue
                    
                    # Calculate match score
                    match_score = self._calculate_match_score(farmer, consumer, distance)
                    
                    if match_score > 0.3:  # Minimum match threshold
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
                            'price_compatibility': min(consumer['budget'] / farmer['price'], 1.0),
                            'quantity_match': min(farmer['quantity'] / consumer['quantity'], 1.0),
                            'quality_match': self._check_quality_match(farmer, consumer),
                            'organic_match': self._check_organic_match(farmer, consumer),
                            'farmer_contact': farmer['contact'],
                            'consumer_contact': consumer['contact'],
                            'farmer_location': farmer['location'],
                            'consumer_location': consumer['location'],
                            'farmer_coordinates': farmer['coordinates'],
                            'consumer_coordinates': consumer['coordinates']
                        }
                        matches.append(match)
            
            # Sort matches
            if sort_by == "match_score":
                matches.sort(key=lambda x: x['match_score'], reverse=True)
            elif sort_by == "distance":
                matches.sort(key=lambda x: x['distance'])
            elif sort_by == "price":
                matches.sort(key=lambda x: x['farmer_price'])
            elif sort_by == "quantity":
                matches.sort(key=lambda x: x['quantity_available'], reverse=True)
            
            return matches
            
        except Exception as e:
            print(f"Error finding matches: {e}")
            return []
    
    def _calculate_distance(self, coord1: Tuple[float, float], 
                          coord2: Tuple[float, float]) -> float:
        """Calculate distance between two coordinates in miles"""
        try:
            distance_km = geodesic(coord1, coord2).kilometers
            distance_miles = distance_km * 0.621371  # Convert to miles
            return round(distance_miles, 1)
        except Exception:
            return 999.9  # Return large distance if calculation fails
    
    def _calculate_match_score(self, farmer: Dict[str, Any], 
                              consumer: Dict[str, Any], 
                              distance: float) -> float:
        """Calculate overall match score between farmer and consumer"""
        try:
            # Price compatibility (0-1)
            price_score = min(consumer['budget'] / farmer['price'], 1.0)
            
            # Quantity compatibility (0-1)
            quantity_score = min(farmer['quantity'] / consumer['quantity'], 1.0)
            if consumer.get('flexible_quantity', False):
                quantity_score = max(quantity_score, 0.7)  # Bonus for flexibility
            
            # Distance score (0-1, closer is better)
            distance_score = max(0, 1 - (distance / consumer['max_distance']))
            
            # Quality compatibility (0-1)
            quality_score = 1.0 if farmer['quality'] in consumer['preferred_quality'] else 0.5
            
            # Organic compatibility (0-1)
            organic_score = self._check_organic_match(farmer, consumer)
            
            # Weighted overall score
            overall_score = (
                price_score * 0.25 +
                quantity_score * 0.25 +
                distance_score * 0.20 +
                quality_score * 0.15 +
                organic_score * 0.15
            )
            
            return round(overall_score, 3)
            
        except Exception as e:
            print(f"Error calculating match score: {e}")
            return 0.0
    
    def _check_quality_match(self, farmer: Dict[str, Any], 
                            consumer: Dict[str, Any]) -> float:
        """Check quality compatibility"""
        if farmer['quality'] in consumer['preferred_quality']:
            return 1.0
        else:
            return 0.5  # Partial match
    
    def _check_organic_match(self, farmer: Dict[str, Any], 
                            consumer: Dict[str, Any]) -> float:
        """Check organic certification compatibility"""
        organic_pref = consumer['organic_preference']
        farmer_organic = farmer['organic']
        
        if organic_pref == "Required" and farmer_organic:
            return 1.0
        elif organic_pref == "Required" and not farmer_organic:
            return 0.0
        elif organic_pref == "Preferred" and farmer_organic:
            return 1.0
        elif organic_pref == "Preferred" and not farmer_organic:
            return 0.7
        else:  # No preference
            return 1.0
    
    def create_matches_map(self, matches: List[Dict[str, Any]]):
        """Create an interactive map showing farmer-consumer matches"""
        try:
            if not matches:
                return go.Figure()
            
            # Prepare data for plotting
            farmer_lats = []
            farmer_lons = []
            farmer_names = []
            farmer_crops = []
            
            consumer_lats = []
            consumer_lons = []
            consumer_names = []
            consumer_crops = []
            
            # Lines connecting matches
            line_lats = []
            line_lons = []
            
            for match in matches:
                # Farmer points
                farmer_coord = match['farmer_coordinates']
                farmer_lats.append(farmer_coord[0])
                farmer_lons.append(farmer_coord[1])
                farmer_names.append(f"{match['farmer_name']} ({match['crop']})")
                farmer_crops.append(match['crop'])
                
                # Consumer points
                consumer_coord = match['consumer_coordinates']
                consumer_lats.append(consumer_coord[0])
                consumer_lons.append(consumer_coord[1])
                consumer_names.append(f"{match['consumer_name']} ({match['crop']})")
                consumer_crops.append(match['crop'])
                
                # Connection lines
                line_lats.extend([farmer_coord[0], consumer_coord[0], None])
                line_lons.extend([farmer_coord[1], consumer_coord[1], None])
            
            # Create figure
            fig = go.Figure()
            
            # Add connection lines
            fig.add_trace(go.Scattermapbox(
                lat=line_lats,
                lon=line_lons,
                mode='lines',
                line=dict(width=2, color='gray'),
                name='Connections',
                showlegend=False,
                hoverinfo='skip'
            ))
            
            # Add farmer markers
            fig.add_trace(go.Scattermapbox(
                lat=farmer_lats,
                lon=farmer_lons,
                mode='markers',
                marker=dict(size=12, color='green'),
                text=farmer_names,
                name='Farmers',
                hovertemplate='<b>%{text}</b><br>Latitude: %{lat}<br>Longitude: %{lon}<extra></extra>'
            ))
            
            # Add consumer markers
            fig.add_trace(go.Scattermapbox(
                lat=consumer_lats,
                lon=consumer_lons,
                mode='markers',
                marker=dict(size=12, color='blue'),
                text=consumer_names,
                name='Consumers',
                hovertemplate='<b>%{text}</b><br>Latitude: %{lat}<br>Longitude: %{lon}<extra></extra>'
            ))
            
            # Update layout
            fig.update_layout(
                mapbox=dict(
                    style="open-street-map",
                    center=dict(lat=39.8283, lon=-98.5795),  # Center of US
                    zoom=3
                ),
                height=500,
                title="Farmer-Consumer Matches Geographic Distribution"
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating matches map: {e}")
            return go.Figure()
    
    def export_matches(self, matches: List[Dict[str, Any]]) -> str:
        """Export matches data as CSV string"""
        try:
            if not matches:
                return "No matches to export"
            
            # Prepare CSV data
            output = io.StringIO()
            writer = csv.writer(output)
            
            # Write header
            writer.writerow([
                'Farmer Name', 'Consumer Name', 'Crop', 'Quantity Available (tons)',
                'Quantity Needed (tons)', 'Farmer Price ($/ton)', 'Consumer Budget ($/ton)',
                'Distance (miles)', 'Match Score', 'Price Compatibility',
                'Farmer Contact', 'Consumer Contact', 'Farmer Location', 'Consumer Location'
            ])
            
            # Write data rows
            for match in matches:
                writer.writerow([
                    match['farmer_name'],
                    match['consumer_name'],
                    match['crop'],
                    match['quantity_available'],
                    match['quantity_needed'],
                    match['farmer_price'],
                    match['consumer_budget'],
                    match['distance'],
                    f"{match['match_score']:.1%}",
                    f"{match['price_compatibility']:.1%}",
                    match['farmer_contact'],
                    match['consumer_contact'],
                    match['farmer_location'],
                    match['consumer_location']
                ])
            
            return output.getvalue()
            
        except Exception as e:
            print(f"Error exporting matches: {e}")
            return "Error exporting matches"
    
    def get_platform_stats(self) -> Optional[Dict[str, Any]]:
        """Get platform usage statistics"""
        try:
            # Calculate successful matches (simplified logic)
            successful_matches = len(self.matches_data)
            
            # Calculate total volume matched
            total_volume = sum(match.get('quantity', 0) for match in self.matches_data)
            
            return {
                'total_farmers': len(self.farmers_data),
                'total_consumers': len(self.consumers_data),
                'successful_matches': successful_matches,
                'total_volume': total_volume
            }
            
        except Exception as e:
            print(f"Error getting platform stats: {e}")
            return {
                'total_farmers': len(self.farmers_data),
                'total_consumers': len(self.consumers_data),
                'successful_matches': 0,
                'total_volume': 0.0
            }
