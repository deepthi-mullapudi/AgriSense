"""
pipeline/model_saver.py
Saves the best-performing model pipeline.
"""

import os
import pickle

def save_best_model(model_name, model, scaler, encoder, accuracy, output_dir="models"):
    os.makedirs(output_dir, exist_ok=True)

    pipeline = {
        "model": model,
        "scaler": scaler,
        "encoder": encoder,
        "best_model": model_name,
        "accuracy": accuracy
    }

    with open(os.path.join(output_dir, "best_model.pkl"), "wb") as f:
        pickle.dump(pipeline, f)

    with open("reports/best_model_info.txt", "w") as f:
        f.write(f"Best Model: {model_name}\nAccuracy: {accuracy:.4f}\n")

    print(f"💾 Saved best model: {model_name} (Accuracy: {accuracy:.4f})\n")
