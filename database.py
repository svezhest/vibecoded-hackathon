import sqlite3
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Database file
DB_FILE = "real_estate.db"


class Database:
    def __init__(self):
        self.db_file = DB_FILE

    def get_connection(self):
        try:
            conn = sqlite3.connect(self.db_file)
            conn.execute("PRAGMA foreign_keys = ON;")
            return conn
        except Exception as e:
            print(f"Error connecting to SQLite: {e}")
            return None

    def init_db(self):
        conn = self.get_connection()
        if conn:
            cursor = conn.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS properties (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    price REAL NOT NULL,
                    district TEXT NOT NULL,
                    rooms INTEGER NOT NULL,
                    area REAL NOT NULL,
                    property_type TEXT DEFAULT 'apartment',
                    floor INTEGER,
                    total_floors INTEGER,
                    renovation TEXT DEFAULT 'none',
                    has_balcony INTEGER DEFAULT 0,
                    has_parking INTEGER DEFAULT 0,
                    has_elevator INTEGER DEFAULT 0,
                    latitude REAL,
                    longitude REAL,
                    created_at TEXT DEFAULT (datetime('now'))
                )
            """
            )

            conn.commit()
            cursor.close()
            conn.close()
