"""
utils/eda_visualizer.py
Handles basic exploratory data analysis and visualization.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(df, output_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)

    print("📊 Generating EDA visualizations...")

    # Crop distribution
    plt.figure(figsize=(10, 5))
    sns.countplot(y='label', data=df, order=df['label'].value_counts().index, palette='viridis')
    plt.title("Crop Distribution by Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "crop_distribution.png"))
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.drop(columns=["label"]).corr(), annot=True, cmap='coolwarm')
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_correlation.png"))
    plt.close()

    print("✅ EDA plots saved to /reports\n")
