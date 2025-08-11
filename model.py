# model.py
import os
import numpy as np
from joblib import load
from train_model import train_and_save, MODEL_PATH, META_PATH

def ensure_model(n_features=5):
    # If model files do not exist, train
    if not (os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)):
        train_and_save(n_features=n_features)

ensure_model()

model = load(MODEL_PATH)
meta = load(META_PATH)  # dict: { "mean": ..., "std": ... }

def predict(features):
    """
    features: list or 1-D array length n_features
    returns: float prediction
    """
    arr = np.asarray(features, dtype=float).reshape(1, -1)
    pred = model.predict(arr)[0]
    return float(pred)

def get_meta():
    return meta
