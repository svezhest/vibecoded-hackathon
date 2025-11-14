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
        
        # Custom row factory to ensure proper types
        def dict_factory(cursor, row):
            d = {}
            for idx, col in enumerate(cursor.description):
                key = col[0]
                value = row[idx]
                # Ensure rooms is a number
                if key == "rooms" and value is not None:
                    try:
                        value = float(value)
                    except (ValueError, TypeError):
                        value = 1.0  # Default value
                d[key] = value
            return d
            
        cursor.row_factory = dict_factory
        
        cursor.execute("SELECT * FROM properties")
        self.properties = cursor.fetchall()
        
        # Extract feature vectors
        self.feature_vectors = [self._extract_features(prop) for prop in self.properties]
        
        # Fit KNN model if we have data
        if self.feature_vectors:
            try:
                self.nn_model.fit(self.feature_vectors)
            except Exception as e:
                print(f"Error fitting model during load_properties: {e}")
        else:
            # Clear the model if no data
            self.feature_vectors = []
            self.properties = []
        
        cursor.close()
        connection.close()
    
    def _euclidean_distance(self, features1: List[float], features2: List[float]) -> float:
        """Calculate Euclidean distance between two feature vectors"""
        if len(features1) != len(features2):
            raise ValueError("Feature vectors must have the same length")
        
        squared_diffs = [(f1 - f2) ** 2 for f1, f2 in zip(features1, features2)]
        return math.sqrt(sum(squared_diffs))
    
    def _extract_features(self, property_data: Dict[str, Any]) -> List[float]:
        """Extract numerical features from property data for KNN with weighted features"""
        features = []
        
        # Debug: Print property data
        # print(f"Extracting features from: {property_data}")
        
        # Price (normalized) - highest weight
        price = property_data["price"]
        if price is None:
            price = 0.0
        # Scale price by a high weight factor
        features.append(float(price) * 1000000.0)
        
        # Property type (one-hot encoding: apartment=0, house=1, studio=2) - high weight
        type_map = {"apartment": 0.0, "house": 1.0, "studio": 2.0}
        prop_type = property_data.get("property_type", "apartment")
        # Scale property type by a high weight factor
        features.append(float(type_map.get(prop_type, 0.0)) * 10000.0)
        
        # Rooms - medium weight
        rooms = property_data["rooms"]
        if rooms is None:
            rooms = 0.0
        # Ensure rooms is float and scale by medium weight
        rooms = float(rooms)
        features.append(rooms * 1000.0)
        
        # Area - lower weight
        area = property_data["area"]
        if area is None:
            area = 0.0
        # Scale area by lower weight
        features.append(float(area) * 500.0)  # Increased weight for area to make it more important
        
        # Floor and total floors ratio - low weight
        total_floors = property_data.get("total_floors")
        floor = property_data.get("floor")
        if total_floors and total_floors > 0 and floor is not None:
            ratio = floor / total_floors
            features.append(float(ratio) * 10.0)
        else:
            features.append(0.5 * 10.0)  # Default middle floor with low weight
            
        # Binary features - lowest weight
        features.append((1.0 if property_data.get("has_balcony", False) else 0.0) * 1.0)
        features.append((1.0 if property_data.get("has_parking", False) else 0.0) * 1.0)
        features.append((1.0 if property_data.get("has_elevator", False) else 0.0) * 1.0)
        
        # Renovation level (none=0, cosmetic=1, euro=2, designer=3) - lowest weight
        renovation_map = {"none": 0.0, "cosmetic": 1.0, "euro": 2.0, "designer": 3.0}
        renovation = property_data.get("renovation", "none")
        features.append(float(renovation_map.get(renovation, 0.0)) * 1.0)
        
        # Geographic features - lowest weight
        latitude = property_data.get("latitude")
        longitude = property_data.get("longitude")
        if latitude is not None and longitude is not None:
            features.append(float(latitude) * 1.0)
            features.append(float(longitude) * 1.0)
        else:
            features.append(0.0)  # Default value
            features.append(0.0)
            
        # Debug: Check for None or NaN in features
        import math
        for i, val in enumerate(features):
            if val is None or (isinstance(val, float) and math.isnan(val)):
                print(f"Feature {i} is None or NaN: {val}")
                features[i] = 0.0
                
        return features
    
    def _extract_requirements_features(self, requirements: Dict[str, Any]) -> List[float]:
        """Extract features from user requirements with weighted features"""
        features = []
        
        # Debug: Print requirements
        # print(f"Extracting features from requirements: {requirements}")
        
        # Use min_price as the target - highest weight
        min_price = requirements.get("min_price", 0.0)
        if min_price is None: min_price = 0.0
        # Scale price by same high weight factor as in _extract_features
        features.append(float(min_price) * 1000000.0)
        
        # Property type preference - high weight
        type_map = {"apartment": 0.0, "house": 1.0, "studio": 2.0}
        prop_type = requirements.get("property_type", "apartment")
        if prop_type is None:
            prop_type = "apartment"
        # Scale property type by same high weight factor
        features.append(float(type_map.get(prop_type, 0.0)) * 10000.0)
        
        # Rooms - medium weight
        if "rooms" in requirements and requirements["rooms"] is not None:
            rooms = requirements["rooms"]
            # Ensure rooms is float and scale by same medium weight
            rooms = float(rooms)
            features.append(rooms * 1000.0)
        else:
            # If rooms not specified, use a neutral value (e.g., 2.5 which is between 2 and 3)
            features.append(2.5 * 1000.0)
        
        # Desired area - lower weight
        desired_area = requirements.get("area", 50)  # Use "area" from requirements
        if desired_area is None:
            desired_area = 50
        # Scale area by same lower weight (increased to 500.0 to match _extract_features)
        features.append(float(desired_area) * 500.0)
        
        # Floor preference (default 0.5 for middle floors) - low weight
        features.append(0.5 * 10.0)
        
        # Binary preferences - lowest weight
        features.append((1.0 if requirements.get("has_balcony", False) else 0.0) * 1.0)
        features.append((1.0 if requirements.get("has_parking", False) else 0.0) * 1.0)
        features.append((1.0 if requirements.get("has_elevator", False) else 0.0) * 1.0)
        
        # Renovation preference - lowest weight
        renovation_map = {"none": 0.0, "cosmetic": 1.0, "euro": 2.0, "designer": 3.0}
        renovation = requirements.get("renovation", "none")
        if renovation is None:
            renovation = "none"
        features.append(float(renovation_map.get(renovation, 0.0)) * 1.0)
        
        # Geographic preferences (default 0,0) - lowest weight
        features.append(0.0)
        features.append(0.0)
        
        # Debug: Check for None or NaN in features
        import math
        for i, val in enumerate(features):
            if val is None or (isinstance(val, float) and math.isnan(val)):
                print(f"Requirement feature {i} is None or NaN: {val}")
                features[i] = 0.0
                
        return features
    
    def _find_k_nearest(self, query_features: List[float], k: int) -> List[Tuple[float, Dict[str, Any]]]:
        """Find k nearest neighbors using scikit-learn KNN"""
        if not self.feature_vectors:
            return []
            
        # Debug: Print query features to check for NaN or None
        import math
        for i, val in enumerate(query_features):
            if val is None or (isinstance(val, float) and math.isnan(val)):
                print(f"Query feature {i} is None or NaN: {val}")
                # Replace None or NaN with 0.0
                query_features[i] = 0.0
        
        # Reshape query for sklearn (1 sample, n_features)
        query_array = np.array(query_features).reshape(1, -1)
        
        # Ensure k is not greater than the number of samples
        n_samples = len(self.feature_vectors)
        k_actual = min(k, n_samples)
        
        # Debug: Print feature vectors to check for NaN
        for i, fv in enumerate(self.feature_vectors):
            for j, val in enumerate(fv):
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    print(f"Feature vector {i}, feature {j} is None or NaN: {val}")
                    # Replace None or NaN with 0.0
                    self.feature_vectors[i][j] = 0.0
        
        # Retrain the model with cleaned feature vectors
        if self.feature_vectors:
            try:
                self.nn_model.fit(self.feature_vectors)
            except Exception as e:
                print(f"Error fitting model: {e}")
                return []
        
        # Find k nearest neighbors
        try:
            distances, indices = self.nn_model.kneighbors(query_array, n_neighbors=k_actual)
        except Exception as e:
            print(f"Error in kneighbors: {e}")
            return []
        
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

        # Ensure required fields have default values
        property_data = property_data.copy()  # Don't modify the original
        if "price" not in property_data or property_data["price"] is None:
            property_data["price"] = 0.0
        if "district" not in property_data or property_data["district"] is None:
            property_data["district"] = "Unknown"
        if "rooms" not in property_data or property_data["rooms"] is None:
            property_data["rooms"] = 1.0
        if "area" not in property_data or property_data["area"] is None:
            property_data["area"] = 0.0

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
        
        # Extract feature vector for the new property
        feature_vector = self._extract_features(property_data)
        self.feature_vectors.append(feature_vector)
        
        # Retrain the KNN model with all feature vectors
        if self.feature_vectors:
            try:
                self.nn_model.fit(self.feature_vectors)
            except Exception as e:
                print(f"Error fitting model after adding property: {e}")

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
        # Debug: Print requirements to see all fields
        print(f"Requirements received: {requirements}")
        
        # Extract user requirements
        req_features = self._extract_requirements_features(requirements)
        
        # Step 1: Use KNN model to find globally similar properties
        knn_results = self._find_k_nearest(req_features, k * 2)  # Get more candidates
        candidates = [prop for dist, prop in knn_results]
        
        # Step 2: Apply hard filters to KNN results
        filtered = []
        
        # Handle min_price and max_price with defaults
        min_price = requirements.get("min_price", 0.0)
        if min_price is None:
            min_price = 0.0
        max_price = requirements.get("max_price", 999999999999999.0)  # Very large number as default
        if max_price is None:
            max_price = 999999999999999.0
        
        # Convert districts to lowercase for case-insensitive comparison, if districts are specified
        target_districts = None
        if "districts" in requirements and requirements["districts"]:
            target_districts = [d.lower() for d in requirements["districts"]]
        
        for i, prop in enumerate(candidates):
            print(f"Checking candidate {i}: prop['rooms'] = {prop['rooms']} (type: {type(prop['rooms'])})")
            
            # Price filter
            price_ok = min_price <= prop["price"] <= max_price
            
            # Check district condition only if districts are specified
            district_ok = True
            if target_districts is not None:
                district_ok = prop["district"].lower() in target_districts
            
            # Check rooms condition only if rooms is specified and not None
            rooms_ok = True
            if "rooms" in requirements and requirements["rooms"] is not None:
                # Debug: Check types and values
                prop_rooms = prop["rooms"]
                req_rooms = requirements["rooms"]
                print(f"Comparing rooms: prop_rooms={prop_rooms} (type: {type(prop_rooms)}), req_rooms={req_rooms} (type: {type(req_rooms)})")
                
                # Handle None values in property
                if prop_rooms is None:
                    prop_rooms = 0
                
                # Convert both to float for comparison
                try:
                    prop_rooms = float(prop_rooms)
                    req_rooms = float(req_rooms)
                    rooms_ok = prop_rooms == req_rooms
                except (ValueError, TypeError) as e:
                    print(f"Error converting rooms to float: {e}")
                    rooms_ok = False
                
                print(f"Rooms comparison result: {rooms_ok}")
            # If rooms is in requirements but is None, we don't filter by rooms (treat as unspecified)
            elif "rooms" in requirements and requirements["rooms"] is None:
                print("Rooms is None in requirements, not filtering by rooms")
                rooms_ok = True
            
            if price_ok and district_ok and rooms_ok:
                filtered.append(prop)
        
        # If KNN + hard filter gives enough results, use them
        if len(filtered) >= k:
            candidates = filtered[:k]
        else:
            # Fall back: use soft filters and re-rank by similarity
            try:
                candidates = self._apply_soft_filters(requirements)
                if not candidates:
                    print("No candidates found in soft filters")
                    return []
                
                # Re-rank by similarity (same metric as KNN)
                req_features = self._extract_requirements_features(requirements)
                candidate_distances = []
                for i, candidate in enumerate(candidates):
                    try:
                        candidate_features = self._extract_features(candidate)
                        # Debug: Check feature vectors
                        print(f"Candidate {i} features: {candidate_features}")
                        print(f"Req features: {req_features}")
                        
                        # Calculate distance
                        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(req_features, candidate_features)))
                        candidate_distances.append((distance, candidate))
                    except Exception as e:
                        print(f"Error calculating distance for candidate {i}: {e}")
                        continue
                
                if not candidate_distances:
                    print("No valid candidate distances calculated")
                    return []
                    
                candidate_distances.sort(key=lambda x: x[0])
                candidates = [prop for dist, prop in candidate_distances[:k]]
            except Exception as e:
                print(f"Error in soft filters or re-ranking: {e}")
                return []
        
        # Final ranking with scores
        ranked = []
        for i, candidate in enumerate(candidates):
            try:
                score = self._calculate_similarity_score(candidate, requirements)
                ranked.append({
                    "property": candidate,
                    "score": score,
                    "match_details": self._get_match_details(candidate, requirements),
                })
            except Exception as e:
                print(f"Error calculating score for candidate {i}: {e}")
                continue
        
        if not ranked:
            print("No ranked candidates")
            return []

        # Sort by score in descending order (highest score first)
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked

    def _apply_hard_filters(self, requirements):
        """Apply must-have criteria"""
        try:
            connection = self.db.get_connection()
            cursor = connection.cursor()
            
            # Custom row factory to ensure proper types
            def dict_factory(cursor, row):
                d = {}
                for idx, col in enumerate(cursor.description):
                    key = col[0]
                    value = row[idx]
                    # Ensure rooms is a number
                    if key == "rooms" and value is not None:
                        try:
                            value = float(value)
                        except (ValueError, TypeError):
                            value = 1.0  # Default value
                    d[key] = value
                return d
                
            cursor.row_factory = dict_factory

            # Handle max_price with default
            max_price = requirements.get("max_price", 999999999999999.0)
            if max_price is None:
                max_price = 999999999999999.0

            # Build query based on whether rooms is specified and not None
            if "rooms" in requirements and requirements["rooms"] is not None:
                query = """
                    SELECT * FROM properties 
                    WHERE price BETWEEN ? AND ? 
                    AND rooms = ?
                """
                params = [
                    requirements.get("min_price", 0.0),
                    max_price,
                    requirements["rooms"],
                ]
            else:
                query = """
                    SELECT * FROM properties 
                    WHERE price BETWEEN ? AND ?
                """
                params = [
                    requirements.get("min_price", 0.0),
                    max_price,
                ]

            print(f"Executing hard filter query: {query}")
            print(f"With params: {params}")
            
            cursor.execute(query, params)
            all_properties = cursor.fetchall()
            
            print(f"Found {len(all_properties)} properties in hard filter")

            # Filter by district in Python for proper Cyrillic case-insensitive matching, if districts are specified
            results = []
            if "districts" in requirements and requirements["districts"]:
                target_districts = [d.lower() for d in requirements["districts"]]
                for prop in all_properties:
                    if prop["district"].lower() in target_districts:
                        results.append(prop)
            else:
                # If no districts specified, include all properties
                results = all_properties

            cursor.close()
            connection.close()
            
            print(f"Returning {len(results)} results from hard filters")
            
            return results
        except Exception as e:
            print(f"Error in _apply_hard_filters: {e}")
            return []

    def _apply_soft_filters(self, requirements):
        """Apply relaxed criteria when hard filters return few results"""
        try:
            connection = self.db.get_connection()
            cursor = connection.cursor()
            
            # Custom row factory to ensure proper types
            def dict_factory(cursor, row):
                d = {}
                for idx, col in enumerate(cursor.description):
                    key = col[0]
                    value = row[idx]
                    # Ensure rooms is a number
                    if key == "rooms" and value is not None:
                        try:
                            value = float(value)
                        except (ValueError, TypeError):
                            value = 1.0  # Default value
                    d[key] = value
                return d
                
            cursor.row_factory = dict_factory

            # Handle max_price with default
            max_price = requirements.get("max_price", 999999999999999.0)
            if max_price is None:
                max_price = 999999999999999.0
            if max_price == float('inf'):
                cap_max_price = 999999999
            else:
                cap_max_price = max_price * 1.1

            # Handle min_price
            min_price = requirements.get("min_price", 0.0)
            if min_price is None:
                min_price = 0.0
            min_price = min_price * 0.9

            # Build query based on whether rooms is specified and not None
            if "rooms" in requirements and requirements["rooms"] is not None:
                query = """
                    SELECT * FROM properties 
                    WHERE price BETWEEN ? AND ? 
                    AND rooms BETWEEN ? AND ?
                """
                rooms_val = requirements["rooms"]
                params = [
                    min_price,
                    cap_max_price,
                    max(1, rooms_val - 1),
                    rooms_val + 1,
                ]
            else:
                query = """
                    SELECT * FROM properties 
                    WHERE price BETWEEN ? AND ?
                """
                params = [
                    min_price,
                    cap_max_price,
                ]

            print(f"Executing soft filter query: {query}")
            print(f"With params: {params}")
            
            cursor.execute(query, params)
            all_properties = cursor.fetchall()
            
            print(f"Found {len(all_properties)} properties in soft filter")

            # Filter by district in Python for proper Cyrillic case-insensitive matching, if districts are specified
            results = []
            if "districts" in requirements and requirements["districts"]:
                target_districts = [d.lower() for d in requirements["districts"]]
                for prop in all_properties:
                    if prop["district"].lower() in target_districts:
                        results.append(prop)
            else:
                # If no districts specified, include all properties
                results = all_properties

            cursor.close()
            connection.close()
            
            print(f"Returning {len(results)} results from soft filters")
            
            return results
        except Exception as e:
            print(f"Error in _apply_soft_filters: {e}")
            return []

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
        """Calculate overall similarity score (0-100) with prioritized features"""
        score = 0

        # 1. Price similarity - highest priority
        min_price = requirements.get("min_price", 0.0)
        max_price = requirements.get("max_price", 999999999999999.0)
        if min_price is None: min_price = 0.0
        if max_price is None: max_price = 999999999999999.0
        
        # Only calculate price similarity if we have valid price range
        if (min_price is not None and max_price is not None and 
            min_price != float('inf') and max_price != float('-inf') and
            min_price <= max_price):
            # Use min_price as the target since user specified minimum
            price_target = min_price
            if price_target > 0 and candidate["price"] >= price_target:  # Only score if price is acceptable
                # Better score for lower prices above minimum
                price_ratio = candidate["price"] / price_target
                # Score decreases as price increases above minimum
                price_score = max(0, 20 * (2 - price_ratio))  # Up to 2x the minimum price gets some score
                score += price_score

        # 2. Property type similarity - high priority
        req_prop_type = requirements.get("property_type", "apartment")
        candidate_prop_type = candidate.get("property_type")
        if (req_prop_type is not None and candidate_prop_type is not None and 
            candidate_prop_type == req_prop_type):
            score += 25  # High score for matching property type

        # 3. Rooms - medium priority
        req_rooms = requirements.get("rooms")
        if req_rooms is not None:
            # Exact match gets full score
            if candidate["rooms"] == req_rooms:
                score += 20
            # Close match gets partial score
            elif abs(candidate["rooms"] - req_rooms) == 1:
                score += 10

        # 4. Area - lower priority, but closer is better
        desired_area = requirements.get("area", 50.0)
        if (desired_area is not None and candidate.get("area") is not None):
            area_diff = abs(candidate["area"] - desired_area)
            if area_diff <= 10:  # Within 10 sqm is good
                score += 15
            elif area_diff <= 20:  # Within 20 sqm is acceptable
                score += 10
            elif area_diff <= 30:  # Within 30 sqm is somewhat acceptable
                score += 5

        # 5. Feature similarity (balcony, parking, elevator, renovation) - lowest priority
        feature_score = 0
        feature_count = 0

        # Check balcony
        has_balcony_req = requirements.get("has_balcony")
        if has_balcony_req is not None:
            if has_balcony_req and candidate.get("has_balcony"):
                feature_score += 1
            feature_count += 1

        # Check parking
        has_parking_req = requirements.get("has_parking")
        if has_parking_req is not None:
            if has_parking_req and candidate.get("has_parking"):
                feature_score += 1
            feature_count += 1

        # Check elevator
        has_elevator_req = requirements.get("has_elevator")
        if has_elevator_req is not None:
            if has_elevator_req and candidate.get("has_elevator"):
                feature_score += 1
            feature_count += 1

        # Check renovation
        renovation_req = requirements.get("renovation")
        if renovation_req is not None:
            if candidate.get("renovation") == renovation_req:
                feature_score += 1
            feature_count += 1

        # Calculate feature score if there are features to compare
        if feature_count is not None and feature_count > 0:
            try:
                score += 15 * (feature_score / feature_count)  # Lower weight for amenities
            except (ZeroDivisionError, TypeError) as e:
                print(f"Error calculating feature score: {e}")

        # Ensure score is a valid number
        if not isinstance(score, (int, float)) or score is None:
            score = 0
            
        return min(100, max(0, score))  # Ensure score is between 0 and 100

    def _get_match_details(self, candidate, requirements):
        """Generate human-readable match details"""
        details = []

        # Price details
        min_price = requirements.get("min_price")
        max_price = requirements.get("max_price")
        if min_price is not None and max_price is not None:
            if candidate["price"] < min_price:
                diff = min_price - candidate['price']
                details.append(
                    f"Цена ниже запрошенной на {diff:,.0f} руб"
                )
            elif candidate["price"] > max_price:
                diff = candidate['price'] - max_price
                details.append(
                    f"Цена выше запрошенной на {diff:,.0f} руб"
                )
            else:
                details.append("Цена в запрошенном диапазоне")

        # Area details
        desired_area = requirements.get("area")
        if desired_area is not None:
            area_diff = candidate["area"] - desired_area
            if abs(area_diff) > 5:
                details.append(
                    f"Площадь {'больше' if area_diff > 0 else 'меньше'} на {abs(area_diff):.0f} м²"
                )

        return details
