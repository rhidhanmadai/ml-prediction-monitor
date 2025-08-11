import sqlite3

DB_NAME = "predictions.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        input_data TEXT,
        prediction FLOAT,
        flagged INTEGER,
        reason TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    conn.close()

def insert_prediction(input_data, prediction, flagged, reason):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO predictions (input_data, prediction, flagged, reason)
    VALUES (?, ?, ?, ?)
    """, (input_data, prediction, flagged, reason))
    conn.commit()
    conn.close()
