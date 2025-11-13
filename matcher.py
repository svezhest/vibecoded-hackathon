import math
from database import Database
import json
from typing import List, Dict, Any, Tuple

class PropertyMatcher:
    def __init__(self):
        self.db = Database()
        self.db.init_db()  # Ensure database and table are created
        self.properties = []  # Store properties for KNN
        self._load_properties()  # Load existing properties

    def _load_properties(self):
        """Load all properties from database into memory"""
        connection = self.db.get_connection()
        cursor = connection.cursor()
        cursor.row_factory = lambda cursor, row: {
            col[0]: row[idx] for idx, col in enumerate(cursor.description)
        }
        
        cursor.execute("SELECT * FROM properties")
        self.properties = cursor.fetchall()
        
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
        """Find k nearest neighbors using Euclidean distance"""
        # Calculate distances to all properties
        distances = []
        for prop in self.properties:
            prop_features = self._extract_features(prop)
            distance = self._euclidean_distance(query_features, prop_features)
            distances.append((distance, prop))
        
        # Sort by distance and return k nearest
        distances.sort(key=lambda x: x[0])
        return distances[:k]
    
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
        Find k best matches using hybrid approach with KNN:
        - Hard filters: budget, district, rooms
        - KNN for ranking based on feature similarity
        """
        # First apply hard filters
        candidates = self._apply_hard_filters(requirements)

        if len(candidates) < k:
            candidates = self._apply_soft_filters(requirements)

        # Use KNN to rank candidates
        if candidates:
            # Get the feature vector for the requirements
            req_features = self._extract_requirements_features(requirements)
            
            # Find k nearest neighbors among candidates
            candidate_distances = []
            for candidate in candidates:
                candidate_features = self._extract_features(candidate)
                distance = self._euclidean_distance(req_features, candidate_features)
                candidate_distances.append((distance, candidate))
            
            # Sort by distance (closest first) and convert to match format
            candidate_distances.sort(key=lambda x: x[0])
            ranked = []
            
            for distance, candidate in candidate_distances[:k]:
                score = self._calculate_similarity_score(candidate, requirements)
                ranked.append({
                    "property": candidate,
                    "score": score,
                    "match_details": self._get_match_details(candidate, requirements),
                })
            
            return ranked
        
        # Fall back to original ranking if no candidates
        ranked = self._rank_candidates(candidates, requirements)
        return ranked[:k]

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
        if max_price == float('inf'):
            max_price = 999999999  # Use a large number instead of inf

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
