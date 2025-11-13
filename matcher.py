import math
from database import Database
import json
from typing import List, Dict, Any, Tuple
from sklearn.neighbors import NearestNeighbors
import numpy as np

class PropertyMatcher:
    def __init__(self):
        self.db = Database()
        self.db.init_db()  # Ensure database and table are created
        self.properties = []  # Store properties for KNN
        self.feature_vectors = []  # Store feature vectors
        self.nn_model = NearestNeighbors(n_neighbors=10, metric='euclidean')  # KNN model
        self._load_properties()  # Load and fit model

    def _load_properties(self):
        """Load all properties from database into memory and fit KNN model"""
        connection = self.db.get_connection()
        cursor = connection.cursor()
        cursor.row_factory = lambda cursor, row: {
            col[0]: row[idx] for idx, col in enumerate(cursor.description)
        }
        
        cursor.execute("SELECT * FROM properties")
        self.properties = cursor.fetchall()
        
        # Extract feature vectors
        self.feature_vectors = [self._extract_features(prop) for prop in self.properties]
        
        # Fit KNN model if we have data
        if self.feature_vectors:
            self.nn_model.fit(self.feature_vectors)
        
        cursor.close()
        connection.close()
    
    def _euclidean_distance(self, features1: List[float], features2: List[float]) -> float:
        """Calculate Euclidean distance between two feature vectors"""
        if len(features1) != len(features2):
            raise ValueError("Feature vectors must have the same length")
        
        squared_diffs = [(f1 - f2) ** 2 for f1, f2 in zip(features1, features2)]
        return math.sqrt(sum(squared_diffs))
    
    def _extract_features(self, property_data: Dict[str, Any]) -> List[float]:
        """Extract numerical features from property data for KNN"""
        features = []
        
        # Price (normalized)
        features.append(property_data["price"])
        
        # Rooms
        features.append(property_data["rooms"])
        
        # Area
        features.append(property_data["area"])
        
        # Floor and total floors ratio
        if property_data["total_floors"]:
            features.append(property_data["floor"] / property_data["total_floors"] if property_data["total_floors"] > 0 else 0.5)
        else:
            features.append(0.5)  # Default middle floor
            
        # Binary features
        features.append(1 if property_data["has_balcony"] else 0)
        features.append(1 if property_data["has_parking"] else 0)
        features.append(1 if property_data["has_elevator"] else 0)
        
        # Property type (one-hot encoding: apartment=0, house=1, studio=2)
        type_map = {"apartment": 0, "house": 1, "studio": 2}
        features.append(type_map.get(property_data["property_type"], 0))
        
        # Renovation level (none=0, cosmetic=1, euro=2, designer=3)
        renovation_map = {"none": 0, "cosmetic": 1, "euro": 2, "designer": 3}
        features.append(renovation_map.get(property_data["renovation"], 0))
        
        # Geographic features
        if property_data["latitude"] and property_data["longitude"]:
            features.append(property_data["latitude"])
            features.append(property_data["longitude"])
        else:
            features.append(0)  # Default value
            features.append(0)
            
        return features
    
    def _extract_requirements_features(self, requirements: Dict[str, Any]) -> List[float]:
        """Extract features from user requirements"""
        features = []
        
        # Use average price as the target price
        price_target = (requirements["min_price"] + requirements["max_price"]) / 2
        features.append(price_target)
        
        # Rooms
        features.append(requirements["rooms"])
        
        # Desired area
        features.append(requirements.get("desired_area", 50))  # Default 50 if not specified
        
        # Floor preference (default 0.5 for middle floors)
        features.append(0.5)
        
        # Binary preferences
        features.append(1 if requirements.get("has_balcony", False) else 0)
        features.append(1 if requirements.get("has_parking", False) else 0)
        features.append(1 if requirements.get("has_elevator", False) else 0)
        
        # Property type preference
        type_map = {"apartment": 0, "house": 1, "studio": 2}
        features.append(type_map.get(requirements.get("property_type", "apartment"), 0))
        
        # Renovation preference
        renovation_map = {"none": 0, "cosmetic": 1, "euro": 2, "designer": 3}
        features.append(renovation_map.get(requirements.get("renovation"), 0))
        
        # Geographic preferences (default 0,0)
        features.append(0)
        features.append(0)
        
        return features
    
    def _find_k_nearest(self, query_features: List[float], k: int) -> List[Tuple[float, Dict[str, Any]]]:
        """Find k nearest neighbors using scikit-learn KNN"""
        if not self.feature_vectors:
            return []
            
        # Reshape query for sklearn (1 sample, n_features)
        query_array = np.array(query_features).reshape(1, -1)
        
        # Find k nearest neighbors
        distances, indices = self.nn_model.kneighbors(query_array, n_neighbors=k)
        
        # Convert to list of (distance, property) tuples
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            results.append((float(dist), self.properties[idx]))
            
        return results
    
    def add_property(self, property_data):
        """Add property to database and update in-memory list"""
        connection = self.db.get_connection()
        cursor = connection.cursor()

        query = """
            INSERT INTO properties (
                price, district, rooms, area, property_type, floor, total_floors,
                renovation, has_balcony, has_parking, has_elevator, latitude, longitude
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        cursor.execute(
            query,
            (
                property_data["price"],
                property_data["district"],
                property_data["rooms"],
                property_data["area"],
                property_data.get("property_type", "apartment"),
                property_data.get("floor"),
                property_data.get("total_floors"),
                property_data.get("renovation", "none"),
                property_data.get("has_balcony", False),
                property_data.get("has_parking", False),
                property_data.get("has_elevator", False),
                property_data.get("latitude"),
                property_data.get("longitude"),
            ),
        )

        connection.commit()
        property_id = cursor.lastrowid
        cursor.close()
        connection.close()

        # Add to in-memory list
        property_data["id"] = property_id
        self.properties.append(property_data)

        return property_id

    def delete_property(self, property_id):
        """Delete property from database and update in-memory list"""
        connection = self.db.get_connection()
        cursor = connection.cursor()

        cursor.execute("DELETE FROM properties WHERE id = ?", (property_id,))
        connection.commit()

        deleted = cursor.rowcount > 0
        cursor.close()
        connection.close()

        if deleted:
            # Remove from in-memory list
            self.properties = [p for p in self.properties if p["id"] != property_id]

        return deleted

    def find_matches(self, requirements, k=10):
        """
        Find k best matches using AI-powered KNN from scikit-learn:
        - Use trained KNN model to find most similar properties globally
        - Apply hard filters to refine results
        - Fall back to soft filters if needed
        """
        # Extract user requirements
        req_features = self._extract_requirements_features(requirements)
        
        # Step 1: Use KNN model to find globally similar properties
        knn_results = self._find_k_nearest(req_features, k * 2)  # Get more candidates
        candidates = [prop for dist, prop in knn_results]
        
        # Step 2: Apply hard filters to KNN results
        filtered = []
        min_price = requirements["min_price"]
        max_price = requirements["max_price"]
        districts = requirements["districts"]
        rooms = requirements["rooms"]
        
        for prop in candidates:
            price_ok = min_price <= prop["price"] <= (max_price if max_price != float('inf') else 999999999)
            district_ok = prop["district"] in districts
            rooms_ok = prop["rooms"] == rooms
            
            if price_ok and district_ok and rooms_ok:
                filtered.append(prop)
        
        # If KNN + hard filter gives enough results, use them
        if len(filtered) >= k:
            candidates = filtered[:k]
        else:
            # Fall back: use soft filters and re-rank by similarity
            candidates = self._apply_soft_filters(requirements)
            if not candidates:
                return []
            
            # Re-rank by similarity (same metric as KNN)
            req_features = self._extract_requirements_features(requirements)
            candidate_distances = []
            for candidate in candidates:
                candidate_features = self._extract_features(candidate)
                distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(req_features, candidate_features)))
                candidate_distances.append((distance, candidate))
            
            candidate_distances.sort(key=lambda x: x[0])
            candidates = [prop for dist, prop in candidate_distances[:k]]
        
        # Final ranking with scores
        ranked = []
        for candidate in candidates:
            score = self._calculate_similarity_score(candidate, requirements)
            ranked.append({
                "property": candidate,
                "score": score,
                "match_details": self._get_match_details(candidate, requirements),
            })
        
        return ranked

    def _apply_hard_filters(self, requirements):
        """Apply must-have criteria"""
        connection = self.db.get_connection()
        cursor = connection.cursor()
        # Configure row factory to return dicts
        cursor.row_factory = lambda cursor, row: {
            col[0]: row[idx] for idx, col in enumerate(cursor.description)
        }

        # Handle infinite max_price
        max_price = requirements["max_price"]

        placeholders = ",".join(["?"] * len(requirements["districts"]))
        query = f"""
            SELECT * FROM properties 
            WHERE price BETWEEN ? AND ? 
            AND district IN ({placeholders})
            AND rooms = ?
        """

        params = [
            requirements["min_price"],
            max_price,
            *requirements["districts"],
            requirements["rooms"],
        ]

        cursor.execute(query, params)
        results = cursor.fetchall()

        cursor.close()
        connection.close()

        return results

    def _apply_soft_filters(self, requirements):
        """Apply relaxed criteria when hard filters return few results"""
        connection = self.db.get_connection()
        cursor = connection.cursor()
        cursor.row_factory = lambda cursor, row: {
            col[0]: row[idx] for idx, col in enumerate(cursor.description)
        }

        # Handle infinite max_price
        max_price = requirements["max_price"]
        if max_price == float('inf'):
            cap_max_price = 999999999
        else:
            cap_max_price = max_price * 1.1

        min_price = requirements["min_price"] * 0.9

        placeholders = ",".join(["?"] * len(requirements["districts"]))
        query = f"""
            SELECT * FROM properties 
            WHERE price BETWEEN ? AND ? 
            AND district IN ({placeholders})
            AND rooms BETWEEN ? AND ?
        """

        params = [
            min_price,
            cap_max_price,
            *requirements["districts"],
            max(1, requirements["rooms"] - 1),
            requirements["rooms"] + 1,
        ]

        cursor.execute(query, params)
        results = cursor.fetchall()

        cursor.close()
        connection.close()

        return results

    def _rank_candidates(self, candidates, requirements):
        """Rank candidates by similarity score"""
        ranked = []

        for candidate in candidates:
            score = self._calculate_similarity_score(candidate, requirements)
            ranked.append(
                {
                    "property": candidate,
                    "score": score,
                    "match_details": self._get_match_details(candidate, requirements),
                }
            )

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked

    def _calculate_similarity_score(self, candidate, requirements):
        """Calculate overall similarity score (0-100)"""
        score = 0

        price_target = (requirements["min_price"] + requirements["max_price"]) / 2
        price_diff = abs(candidate["price"] - price_target) / price_target
        score += 30 * max(0, 1 - price_diff)

        if "desired_area" in requirements:
            area_diff = (
                abs(candidate["area"] - requirements["desired_area"])
                / requirements["desired_area"]
            )
            score += 25 * max(0, 1 - area_diff)

        if candidate.get("property_type") == requirements.get("property_type"):
            score += 15

        feature_score = 0
        feature_count = 0

        if requirements.get("has_balcony") and candidate.get("has_balcony"):
            feature_score += 1
        if requirements.get("has_parking") and candidate.get("has_parking"):
            feature_score += 1
        if requirements.get("has_elevator") and candidate.get("has_elevator"):
            feature_score += 1
        if requirements.get("renovation") and candidate.get(
            "renovation"
        ) == requirements.get("renovation"):
            feature_score += 1

        feature_count = sum(
            [
                requirements.get("has_balcony", False),
                requirements.get("has_parking", False),
                requirements.get("has_elevator", False),
                bool(requirements.get("renovation")),
            ]
        )

        if feature_count > 0:
            score += 30 * (feature_score / feature_count)

        return min(100, score)

    def _get_match_details(self, candidate, requirements):
        """Generate human-readable match details"""
        details = []

        if candidate["price"] < requirements["min_price"]:
            details.append(
                f"Цена ниже запрошенной на {requirements['min_price'] - candidate['price']:,.0f} руб"
            )
        elif candidate["price"] > requirements["max_price"]:
            details.append(
                f"Цена выше запрошенной на {candidate['price'] - requirements['max_price']:,.0f} руб"
            )
        else:
            details.append("Цена в запрошенном диапазоне")

        if "desired_area" in requirements:
            area_diff = candidate["area"] - requirements["desired_area"]
            if abs(area_diff) > 5:
                details.append(
                    f"Площадь {'больше' if area_diff > 0 else 'меньше'} на {abs(area_diff):.0f} м²"
                )

        return details
