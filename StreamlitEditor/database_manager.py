import os
import psycopg2
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from typing import Dict, Any, List, Optional
import json
from datetime import datetime
import pandas as pd

class DatabaseManager:
    """Database manager for agricultural forecasting app"""
    
    def __init__(self):
        self.database_url = os.getenv('DATABASE_URL')
        self.engine = None
        self.Session = None
        
        if self.database_url:
            try:
                self.engine = create_engine(self.database_url)
                self.Session = sessionmaker(bind=self.engine)
                self._initialize_tables()
                print("Database connection established successfully")
            except Exception as e:
                print(f"Database connection failed: {e}")
        else:
            print("DATABASE_URL not found, using file storage as fallback")
    
    def _initialize_tables(self):
        """Initialize database tables"""
        try:
            with self.engine.connect() as conn:
                # Create users table for profiles
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        name VARCHAR(255) NOT NULL,
                        user_type VARCHAR(50) NOT NULL CHECK (user_type IN ('farmer', 'consumer', 'distributor')),
                        email VARCHAR(255) UNIQUE,
                        phone VARCHAR(20),
                        location VARCHAR(255),
                        coordinates_lat DECIMAL(10, 8),
                        coordinates_lon DECIMAL(11, 8),
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                
                # Create farmers table for supply information
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS farmers (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER REFERENCES users(id),
                        name VARCHAR(255) NOT NULL,
                        crop VARCHAR(100) NOT NULL,
                        quantity DECIMAL(10, 2) NOT NULL,
                        price DECIMAL(10, 2) NOT NULL,
                        location VARCHAR(255) NOT NULL,
                        coordinates_lat DECIMAL(10, 8),
                        coordinates_lon DECIMAL(11, 8),
                        harvest_date DATE,
                        quality VARCHAR(50),
                        contact VARCHAR(255),
                        organic BOOLEAN DEFAULT FALSE,
                        notes TEXT,
                        active BOOLEAN DEFAULT TRUE,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                
                # Create consumers table for demand information
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS consumers (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER REFERENCES users(id),
                        name VARCHAR(255) NOT NULL,
                        type VARCHAR(50) NOT NULL,
                        crop VARCHAR(100) NOT NULL,
                        quantity DECIMAL(10, 2) NOT NULL,
                        location VARCHAR(255) NOT NULL,
                        coordinates_lat DECIMAL(10, 8),
                        coordinates_lon DECIMAL(11, 8),
                        budget DECIMAL(10, 2) NOT NULL,
                        deadline DATE,
                        contact VARCHAR(255),
                        preferred_quality JSONB,
                        organic_preference VARCHAR(20),
                        max_distance INTEGER,
                        flexible_quantity BOOLEAN DEFAULT FALSE,
                        notes TEXT,
                        active BOOLEAN DEFAULT TRUE,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                
                # Create matches table to track successful matches
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS matches (
                        id SERIAL PRIMARY KEY,
                        farmer_id INTEGER REFERENCES farmers(id),
                        consumer_id INTEGER REFERENCES consumers(id),
                        crop VARCHAR(100) NOT NULL,
                        quantity DECIMAL(10, 2),
                        agreed_price DECIMAL(10, 2),
                        match_score DECIMAL(4, 3),
                        status VARCHAR(50) DEFAULT 'pending',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        completed_at TIMESTAMP
                    )
                """))
                
                # Create predictions table to store oversupply predictions
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS predictions (
                        id SERIAL PRIMARY KEY,
                        crop VARCHAR(100) NOT NULL,
                        region VARCHAR(100) NOT NULL,
                        prediction_months INTEGER,
                        risk_level VARCHAR(20),
                        risk_probability DECIMAL(4, 3),
                        price_drop DECIMAL(4, 3),
                        confidence DECIMAL(4, 3),
                        risk_factors JSONB,
                        recommendations JSONB,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                
                # Create alerts table for automated alerts
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS alerts (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER REFERENCES users(id),
                        alert_type VARCHAR(50) NOT NULL,
                        crop VARCHAR(100),
                        region VARCHAR(100),
                        threshold_value DECIMAL(4, 3),
                        is_active BOOLEAN DEFAULT TRUE,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        triggered_at TIMESTAMP
                    )
                """))
                
                conn.commit()
                print("Database tables initialized successfully")
                
        except Exception as e:
            print(f"Error initializing database tables: {e}")
    
    def create_user_profile(self, user_data: Dict[str, Any]) -> Optional[int]:
        """Create a new user profile"""
        if not self.engine:
            return None
            
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("""
                    INSERT INTO users (name, user_type, email, phone, location, coordinates_lat, coordinates_lon)
                    VALUES (:name, :user_type, :email, :phone, :location, :lat, :lon)
                    RETURNING id
                """), {
                    'name': user_data['name'],
                    'user_type': user_data['type'],
                    'email': user_data.get('email'),
                    'phone': user_data.get('phone'),
                    'location': user_data['location'],
                    'lat': user_data.get('coordinates', [None, None])[0],
                    'lon': user_data.get('coordinates', [None, None])[1]
                })
                conn.commit()
                return result.fetchone()[0]
                
        except Exception as e:
            print(f"Error creating user profile: {e}")
            return None
    
    def save_farmer_data(self, farmer_data: Dict[str, Any]) -> bool:
        """Save farmer supply data to database"""
        if not self.engine:
            return False
            
        try:
            with self.engine.connect() as conn:
                coords = farmer_data.get('coordinates', (None, None))
                conn.execute(text("""
                    INSERT INTO farmers (name, crop, quantity, price, location, coordinates_lat, coordinates_lon,
                                       harvest_date, quality, contact, organic, notes)
                    VALUES (:name, :crop, :quantity, :price, :location, :lat, :lon,
                           :harvest_date, :quality, :contact, :organic, :notes)
                """), {
                    'name': farmer_data['name'],
                    'crop': farmer_data['crop'],
                    'quantity': farmer_data['quantity'],
                    'price': farmer_data['price'],
                    'location': farmer_data['location'],
                    'lat': coords[0] if coords[0] != (None, None) else None,
                    'lon': coords[1] if coords[1] != (None, None) else None,
                    'harvest_date': farmer_data['harvest_date'],
                    'quality': farmer_data['quality'],
                    'contact': farmer_data['contact'],
                    'organic': farmer_data['organic'],
                    'notes': farmer_data['notes']
                })
                conn.commit()
                return True
                
        except Exception as e:
            print(f"Error saving farmer data: {e}")
            return False
    
    def save_consumer_data(self, consumer_data: Dict[str, Any]) -> bool:
        """Save consumer demand data to database"""
        if not self.engine:
            return False
            
        try:
            with self.engine.connect() as conn:
                coords = consumer_data.get('coordinates', (None, None))
                conn.execute(text("""
                    INSERT INTO consumers (name, type, crop, quantity, location, coordinates_lat, coordinates_lon,
                                         budget, deadline, contact, preferred_quality, organic_preference,
                                         max_distance, flexible_quantity, notes)
                    VALUES (:name, :type, :crop, :quantity, :location, :lat, :lon,
                           :budget, :deadline, :contact, :preferred_quality, :organic_preference,
                           :max_distance, :flexible_quantity, :notes)
                """), {
                    'name': consumer_data['name'],
                    'type': consumer_data['type'],
                    'crop': consumer_data['crop'],
                    'quantity': consumer_data['quantity'],
                    'location': consumer_data['location'],
                    'lat': coords[0] if coords[0] != (None, None) else None,
                    'lon': coords[1] if coords[1] != (None, None) else None,
                    'budget': consumer_data['budget'],
                    'deadline': consumer_data['deadline'],
                    'contact': consumer_data['contact'],
                    'preferred_quality': json.dumps(consumer_data['preferred_quality']),
                    'organic_preference': consumer_data['organic_preference'],
                    'max_distance': consumer_data['max_distance'],
                    'flexible_quantity': consumer_data['flexible_quantity'],
                    'notes': consumer_data['notes']
                })
                conn.commit()
                return True
                
        except Exception as e:
            print(f"Error saving consumer data: {e}")
            return False
    
    def get_farmers_data(self) -> List[Dict[str, Any]]:
        """Retrieve all active farmers data"""
        if not self.engine:
            return []
            
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("""
                    SELECT * FROM farmers WHERE active = TRUE ORDER BY created_at DESC
                """))
                
                farmers = []
                for row in result:
                    farmer = dict(row._mapping)
                    # Convert date to string for JSON serialization
                    if farmer['harvest_date']:
                        farmer['harvest_date'] = farmer['harvest_date'].strftime('%Y-%m-%d')
                    if farmer['created_at']:
                        farmer['created_at'] = farmer['created_at'].strftime('%Y-%m-%d')
                    farmers.append(farmer)
                
                return farmers
                
        except Exception as e:
            print(f"Error retrieving farmers data: {e}")
            return []
    
    def get_consumers_data(self) -> List[Dict[str, Any]]:
        """Retrieve all active consumers data"""
        if not self.engine:
            return []
            
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("""
                    SELECT * FROM consumers WHERE active = TRUE ORDER BY created_at DESC
                """))
                
                consumers = []
                for row in result:
                    consumer = dict(row._mapping)
                    # Parse JSON fields
                    if consumer['preferred_quality']:
                        consumer['preferred_quality'] = json.loads(consumer['preferred_quality'])
                    # Convert date to string for JSON serialization
                    if consumer['deadline']:
                        consumer['deadline'] = consumer['deadline'].strftime('%Y-%m-%d')
                    if consumer['created_at']:
                        consumer['created_at'] = consumer['created_at'].strftime('%Y-%m-%d')
                    consumers.append(consumer)
                
                return consumers
                
        except Exception as e:
            print(f"Error retrieving consumers data: {e}")
            return []
    
    def save_prediction(self, prediction_data: Dict[str, Any]) -> bool:
        """Save oversupply prediction to database"""
        if not self.engine:
            return False
            
        try:
            with self.engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO predictions (crop, region, prediction_months, risk_level, risk_probability,
                                           price_drop, confidence, risk_factors, recommendations)
                    VALUES (:crop, :region, :months, :risk_level, :risk_prob, :price_drop, 
                           :confidence, :risk_factors, :recommendations)
                """), {
                    'crop': prediction_data['crop'],
                    'region': prediction_data['region'],
                    'months': prediction_data.get('months', 6),
                    'risk_level': prediction_data['risk_level'],
                    'risk_prob': prediction_data['risk_probability'],
                    'price_drop': prediction_data['price_drop'],
                    'confidence': prediction_data['confidence'],
                    'risk_factors': json.dumps(prediction_data['risk_factors']),
                    'recommendations': json.dumps(prediction_data['recommendations'])
                })
                conn.commit()
                return True
                
        except Exception as e:
            print(f"Error saving prediction: {e}")
            return False
    
    def get_recent_predictions(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent oversupply predictions"""
        if not self.engine:
            return []
            
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("""
                    SELECT * FROM predictions 
                    ORDER BY created_at DESC 
                    LIMIT :limit
                """), {'limit': limit})
                
                predictions = []
                for row in result:
                    prediction = dict(row._mapping)
                    # Parse JSON fields
                    if prediction['risk_factors']:
                        prediction['risk_factors'] = json.loads(prediction['risk_factors'])
                    if prediction['recommendations']:
                        prediction['recommendations'] = json.loads(prediction['recommendations'])
                    if prediction['created_at']:
                        prediction['created_at'] = prediction['created_at'].strftime('%Y-%m-%d %H:%M:%S')
                    predictions.append(prediction)
                
                return predictions
                
        except Exception as e:
            print(f"Error retrieving predictions: {e}")
            return []
    
    def save_match(self, match_data: Dict[str, Any]) -> bool:
        """Save a successful match to database"""
        if not self.engine:
            return False
            
        try:
            with self.engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO matches (farmer_id, consumer_id, crop, quantity, agreed_price, match_score, status)
                    VALUES (:farmer_id, :consumer_id, :crop, :quantity, :price, :score, :status)
                """), {
                    'farmer_id': match_data['farmer_id'],
                    'consumer_id': match_data['consumer_id'],
                    'crop': match_data['crop'],
                    'quantity': match_data.get('quantity'),
                    'price': match_data.get('agreed_price'),
                    'score': match_data.get('match_score'),
                    'status': match_data.get('status', 'pending')
                })
                conn.commit()
                return True
                
        except Exception as e:
            print(f"Error saving match: {e}")
            return False
    
    def create_alert(self, alert_data: Dict[str, Any]) -> bool:
        """Create a new alert for oversupply monitoring"""
        if not self.engine:
            return False
            
        try:
            with self.engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO alerts (user_id, alert_type, crop, region, threshold_value)
                    VALUES (:user_id, :alert_type, :crop, :region, :threshold)
                """), {
                    'user_id': alert_data.get('user_id'),
                    'alert_type': alert_data['alert_type'],
                    'crop': alert_data.get('crop'),
                    'region': alert_data.get('region'),
                    'threshold': alert_data.get('threshold_value', 0.7)
                })
                conn.commit()
                return True
                
        except Exception as e:
            print(f"Error creating alert: {e}")
            return False
    
    def get_platform_statistics(self) -> Dict[str, Any]:
        """Get platform usage statistics"""
        if not self.engine:
            return {
                'total_farmers': 0,
                'total_consumers': 0,
                'total_matches': 0,
                'total_predictions': 0
            }
            
        try:
            with self.engine.connect() as conn:
                # Count active farmers
                farmers_result = conn.execute(text("SELECT COUNT(*) FROM farmers WHERE active = TRUE"))
                farmers_count = farmers_result.fetchone()[0]
                
                # Count active consumers
                consumers_result = conn.execute(text("SELECT COUNT(*) FROM consumers WHERE active = TRUE"))
                consumers_count = consumers_result.fetchone()[0]
                
                # Count total matches
                matches_result = conn.execute(text("SELECT COUNT(*) FROM matches"))
                matches_count = matches_result.fetchone()[0]
                
                # Count total predictions
                predictions_result = conn.execute(text("SELECT COUNT(*) FROM predictions"))
                predictions_count = predictions_result.fetchone()[0]
                
                return {
                    'total_farmers': farmers_count,
                    'total_consumers': consumers_count,
                    'total_matches': matches_count,
                    'total_predictions': predictions_count
                }
                
        except Exception as e:
            print(f"Error getting platform statistics: {e}")
            return {
                'total_farmers': 0,
                'total_consumers': 0,
                'total_matches': 0,
                'total_predictions': 0
            }