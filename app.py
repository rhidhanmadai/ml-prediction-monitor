# app.py
from flask import Flask, request, jsonify
from db import init_db, insert_prediction
from model import predict, get_meta
from monitor import check_prediction

app = Flask(__name__)
init_db()

@app.route("/predict", methods=["POST"])
def predict_route():
    """
    Accepts JSON:
    {
      "input": "optional metadata string",
      "features": [f1, f2, f3, ...]  # length must match model
    }
    """
    data = request.get_json(force=True, silent=True) or {}
    input_meta = data.get("input", "")
    features = data.get("features")

    # Validate features presence
    if features is None:
        return jsonify({"error": "Missing 'features' in request body"}), 400

    try:
        pred = predict(features)
    except Exception as e:
        return jsonify({"error": f"Model prediction failed: {str(e)}"}), 400

    flagged, reasons = check_prediction(pred, features)
    insert_prediction(input_meta, features, pred, flagged, reasons)

    return jsonify({
        "input": input_meta,
        "prediction": pred,
        "flagged": flagged,
        "reasons": reasons
    }), 200

@app.route("/logs", methods=["GET"])
def get_logs():
    import sqlite3, json
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, input_data, features, prediction, flagged, reason, timestamp FROM predictions ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    conn.close()

    # serialize rows
    out = []
    for r in rows:
        out.append({
            "id": r[0],
            "input": r[1],
            "features": json.loads(r[2]) if r[2] else None,
            "prediction": r[3],
            "flagged": bool(r[4]),
            "reasons": (json.loads(r[5]) if r[5] else None),
            "timestamp": r[6]
        })
    return jsonify(out), 200

if __name__ == "__main__":
    app.run(debug=True)
