# db.py
import sqlite3
import json

DB_NAME = "predictions.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        input_data TEXT,
        features TEXT,
        prediction FLOAT,
        flagged INTEGER,
        reason TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    conn.close()


def insert_prediction(input_data, features, prediction, flagged, reason_list):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    reason = json.dumps(reason_list) if reason_list else None
    cursor.execute("""
    INSERT INTO predictions (input_data, features, prediction, flagged, reason)
    VALUES (?, ?, ?, ?, ?)
    """, (input_data, json.dumps(features), prediction, int(flagged), reason))
    conn.commit()
    conn.close()
