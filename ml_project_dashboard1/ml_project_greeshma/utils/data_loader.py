"""
utils/data_loader.py
Loads and preprocesses the Crop Recommendation dataset.
Handles both normal CSV and quoted CSV formats.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import io

def load_and_preprocess_data(csv_path="data/Crop_recommendation.csv"):
    print("📥 Loading dataset...")

    try:
        df = pd.read_csv(csv_path)
        # If there is only one column, it means the CSV was quoted
        if df.shape[1] == 1:
            print("⚠️ Detected quoted CSV — cleaning format...")
            with open(csv_path, "r", encoding="utf-8") as f:
                content = f.read().replace('"', "")
            df = pd.read_csv(io.StringIO(content))
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        raise

    print(f"✅ Data Loaded: {df.shape[0]} samples, {df.shape[1]} columns.")

    # Validate structure
    if "label" not in df.columns:
        print(f"❌ 'label' column not found. Columns detected: {list(df.columns)}")
        raise KeyError("Your CSV header or delimiter might be incorrect.")

    # Feature/target separation
    X = df.drop(columns=["label"])
    y = df["label"]

    # Encode target
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("✅ Data preprocessing complete.\n")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, encoder, df
