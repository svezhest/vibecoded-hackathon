# Real Estate Matcher API

A FastAPI-based property matching service that helps users find the best real estate listings based on their requirements.

## 🛠 Tech Stack
- **Framework**: [FastAPI](https://fastapi.tiangolo.com/)
- **Database**: SQLite (no server required)
- **Server**: Uvicorn
- **Features**: Property search, filtering, similarity scoring, RESTful API

## 📦 Features
- Add, delete, and search properties
- Smart matching using price, district, rooms, and features
- Interactive API documentation with Swagger UI
- Sample data generator (`seed.py`)

## 🚀 Quick Start

### 1. Activate Virtual Environment
```bash
cd hackathon
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Seed Sample Data
```bash
python3 seed.py
```

### 4. Run the API Server
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 5000
```

### 5. Open API Docs
Visit: [http://localhost:5000/docs](http://localhost:5000/docs)

You’ll see an interactive Swagger UI to test all endpoints.

## 📁 Project Structure
```
hackathon/
├── main.py               # FastAPI app
├── database.py           # SQLite database handler
├── matcher.py            # Property matching logic
├── seed.py               # Adds 20 sample properties
├── requirements.txt      # Python dependencies
├── real_estate.db        # (Generated) SQLite database
└── README.md             # This file
```
