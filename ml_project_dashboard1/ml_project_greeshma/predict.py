"""
predict.py
Predicts the best crop for given soil and weather conditions.
Supports CLI input.
"""

import os
import pickle
import pandas as pd
import sys

MODEL_PATH = "models/best_model.pkl"

def load_pipeline():
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    print(f"✅ Loaded {pipeline['best_model']} Model (Accuracy: {pipeline['accuracy']:.4f})")
    return pipeline

def process_input(data, scaler):
    df = pd.DataFrame([data])
    scaled = scaler.transform(df)
    return df, scaled

def make_prediction(pipeline, data):
    df, scaled = process_input(data, pipeline["scaler"])
    pred = pipeline["model"].predict(scaled)
    label = pipeline["encoder"].inverse_transform(pred)[0]
    print("\n🌱 Input Data:")
    print(df.to_string(index=False))
    print(f"\n✅ Predicted Crop: {label}")
    return label

def parse_cli():
    if len(sys.argv) == 8:
        return {
            "N": float(sys.argv[1]),
            "P": float(sys.argv[2]),
            "K": float(sys.argv[3]),
            "temperature": float(sys.argv[4]),
            "humidity": float(sys.argv[5]),
            "ph": float(sys.argv[6]),
            "rainfall": float(sys.argv[7])
        }
    print("\n⚠️ Usage:")
    print("python predict.py <N> <P> <K> <temperature> <humidity> <ph> <rainfall>")
    print("Example: python predict.py 90 42 43 22.5 80 6.4 200\n")
    return None

if __name__ == "__main__":
    pipeline = load_pipeline()
    data = parse_cli()
    if data:
        make_prediction(pipeline, data)
