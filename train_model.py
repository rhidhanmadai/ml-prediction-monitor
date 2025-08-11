"""
train_model.py
Trains a small RandomForestRegressor on synthetic data and saves:
- model.pkl (model)
- model_meta.pkl (dict with feature_mean and feature_std)
Run once (or it will auto-train on first request).
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from joblib import dump
import os

MODEL_PATH = "model.pkl"
META_PATH = "model_meta.pkl"

def generate_synthetic_data(n_samples=2000, n_features=5, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features))
    # make target a linear combination with some nonlinearity + noise
    coeffs = rng.uniform(-2, 2, size=(n_features,))
    y = X.dot(coeffs) + 0.5 * np.sin(X[:, 0]) + rng.normal(0, 0.5, size=n_samples)
    return X, y

def train_and_save(n_features=5):
    X, y = generate_synthetic_data(n_samples=2000, n_features=n_features)
    model = RandomForestRegressor(n_estimators=100, random_state=0)
    model.fit(X, y)
    feature_mean = X.mean(axis=0)
    feature_std = X.std(axis=0, ddof=0)
    # Save model and meta
    dump(model, MODEL_PATH)
    dump({"mean": feature_mean, "std": feature_std}, META_PATH)
    print(f"Saved model to {MODEL_PATH} and metadata to {META_PATH}")

if __name__ == "__main__":
    # Only retrain if model files don't exist
    if not (os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)):
        train_and_save()
    else:
        print("Model already exists. Delete model.pkl to retrain.")
