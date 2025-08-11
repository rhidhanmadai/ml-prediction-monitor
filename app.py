from flask import Flask, request, jsonify
from db import init_db, insert_prediction
from monitor import check_prediction
import random

app = Flask(__name__)

# Initialize DB on startup
init_db()

@app.route("/predict", methods=["POST"])
def predict():
    """
    Simulates a model prediction and logs it in the database.
    """
    data = request.json
    input_data = data.get("input", "")

    # Fake prediction for demo purposes
    prediction = random.uniform(0, 120)  # Random float between 0 and 120

    flagged, reason = check_prediction(prediction)
    insert_prediction(input_data, prediction, flagged, reason)

    return jsonify({
        "input": input_data,
        "prediction": prediction,
        "flagged": flagged,
        "reason": reason
    }), 200

@app.route("/logs", methods=["GET"])
def get_logs():
    """
    Returns all logged predictions.
    """
    import sqlite3
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    conn.close()
    return jsonify(rows)

if __name__ == "__main__":
    app.run(debug=True)
