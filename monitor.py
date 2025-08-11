# monitor.py
import numpy as np

from model import get_meta

meta = get_meta()
FEATURE_MEAN = np.array(meta["mean"])
FEATURE_STD = np.array(meta["std"])

def check_prediction(prediction, features):
    """
    Returns (flagged: bool, reasons: list[str])
    Checks:
     - prediction within reasonable range (derived heuristically)
     - features not missing, correct length
     - features not far outside training distribution (z-score)
    """
    reasons = []
    flagged = False

    # Basic checks
    if features is None:
        flagged = True
        reasons.append("Missing features")
        return flagged, reasons

    try:
        feats = np.asarray(features, dtype=float)
    except Exception:
        flagged = True
        reasons.append("Features not numeric")
        return flagged, reasons

    # length check
    if feats.ndim != 1 or feats.shape[0] != FEATURE_MEAN.shape[0]:
        flagged = True
        reasons.append(f"Expected {FEATURE_MEAN.shape[0]} features, got {feats.shape[0]}")
        return flagged, reasons

    # Z-score anomaly detection (per feature)
    # if any feature is more than 6 std dev away -> suspicious
    z = np.abs((feats - FEATURE_MEAN) / (FEATURE_STD + 1e-9))
    if np.any(z > 6):
        flagged = True
        reasons.append("Feature(s) extremely outside training distribution (z>6)")

    # If many features are outside 3 sigma -> suspicious
    if np.mean(z > 3) > 0.5:
        flagged = True
        reasons.append("Majority of features outside 3 sigma")

    # Prediction range heuristic:
    # Use training distribution of target approx: typical magnitude = 10*std(features)
    # We'll use a soft bound: if abs(prediction) > 1e3 -> flag (very conservative)
    if abs(prediction) > 1e3:
        flagged = True
        reasons.append("Prediction magnitude unusually large")

    return flagged, reasons
