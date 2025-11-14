from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from matcher import PropertyMatcher
from database import Database
from fastapi.middleware.cors import CORSMiddleware

# Initialize FastAPI app
app = FastAPI(
    title="Real Estate Matcher",
    description="API for property matching and management",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
matcher = PropertyMatcher()
db = Database()

# Initialize database
db.init_db()


# Pydantic models
class PropertyRequest(BaseModel):
    price: float
    district: str
    rooms: int
    area: float
    property_type: Optional[str] = "apartment"
    floor: Optional[int] = None
    total_floors: Optional[int] = None
    renovation: Optional[str] = "none"
    has_balcony: Optional[bool] = False
    has_parking: Optional[bool] = False
    has_elevator: Optional[bool] = False
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class MatchRequirements(BaseModel):
    min_price: Optional[float] = 0.0
    max_price: Optional[float] = None
    districts: Optional[List[str]] = None
    rooms: Optional[int] = None
    area: Optional[float] = None
    property_type: Optional[str] = None
    has_balcony: Optional[bool] = None
    has_parking: Optional[bool] = None
    has_elevator: Optional[bool] = None
    renovation: Optional[str] = None


class MatchRequest(BaseModel):
    requirements: MatchRequirements
    k: int = 10


class MatchResponse(BaseModel):
    count: int
    matches: List[Dict[str, Any]]


# Routes
@app.post("/property", status_code=201)
def add_property(property_data: PropertyRequest):
    """Add new property to database"""
    try:
        property_dict = property_data.model_dump()
        property_id = matcher.add_property(property_dict)
        return {"property_id": property_id, "message": "Property added successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/property/{property_id}")
def delete_property(property_id: int):
    """Delete property from database"""
    try:
        deleted = matcher.delete_property(property_id)
        if deleted:
            return {"message": "Property deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Property not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/match", response_model=MatchResponse)
def find_matches(match_request: MatchRequest):
    """Find best property matches for given requirements"""
    try:
        requirements = match_request.requirements.model_dump()
        k = match_request.k

        matches = matcher.find_matches(requirements, k)

        return {"count": len(matches), "matches": matches}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "Real Estate Matcher"}
