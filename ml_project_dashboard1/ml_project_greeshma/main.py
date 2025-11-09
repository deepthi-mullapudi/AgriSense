"""
main.py
Runs the complete ML workflow for Crop Recommendation System
and generates visual + textual reports.

Includes:
✅ Data Loading
✅ EDA Visualization
✅ Model Training (SVM & Logistic Regression)
✅ Model Evaluation
✅ Model Saving
✅ Bar Graphs (Accuracy + Feature Importance)
✅ Auto Open Reports Folder
"""

from utils.data_loader import load_and_preprocess_data
from utils.eda_visualizer import perform_eda
from utils.evaluator import evaluate_model
from models.svm_classifier import train_svm
from models.logistic_regression import train_logistic_regression
from pipeline.model_saver import save_best_model
import matplotlib.pyplot as plt
import numpy as np
import os
import platform
import subprocess

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)

if __name__ == "__main__":
    print("\n🌾 Starting Crop Recommendation ML Pipeline...\n")

    # Step 1️⃣ Load & preprocess data
    X_train, X_test, y_train, y_test, scaler, encoder, df = load_and_preprocess_data()

    # Step 2️⃣ EDA
    perform_eda(df)

    # Step 3️⃣ Train both models
    svm_model, svm_acc = train_svm(X_train, y_train, X_test, y_test)
    log_model, log_acc = train_logistic_regression(X_train, y_train, X_test, y_test)

    # Step 4️⃣ Evaluate models
    evaluate_model("SVM", svm_model, X_test, y_test, encoder)
    evaluate_model("LogisticRegression", log_model, X_test, y_test, encoder)

    # Step 5️⃣ Compare accuracies and save the best model
    if svm_acc >= log_acc:
        best_model_name, best_model, best_acc = "SVM", svm_model, svm_acc
    else:
        best_model_name, best_model, best_acc = "LogisticRegression", log_model, log_acc

    save_best_model(best_model_name, best_model, scaler, encoder, best_acc)

    # Step 6️⃣ Bar Graph 1 — Model Accuracy Comparison
    print("📊 Creating model accuracy comparison bar chart...")
    models = ["SVM", "Logistic Regression"]
    accuracies = [svm_acc, log_acc]

    plt.figure(figsize=(6, 4))
    plt.bar(models, accuracies, color=["#1f77b4", "#ff7f0e"])
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0.9, 1.0)  # zoom in to highlight difference
    for i, v in enumerate(accuracies):
        plt.text(i, v + 0.001, f"{v:.4f}", ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "model_accuracy_comparison.png"))
    plt.close()
    print("✅ Model accuracy comparison saved to /reports.\n")

    # Step 7️⃣ Bar Graph 2 — Feature Importance (Logistic Regression)
    print("📊 Creating feature importance bar chart (Logistic Regression)...")
    feature_names = df.drop(columns=["label"]).columns
    importance = np.abs(log_model.coef_).mean(axis=0)

    plt.figure(figsize=(8, 4))
    plt.bar(feature_names, importance, color='teal')
    plt.title("Feature Importance (Logistic Regression)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "feature_importance_logistic.png"))
    plt.close()
    print("✅ Feature importance chart saved to /reports.\n")

    # Step 8️⃣ Final message
    print(f"💾 Best Model: {best_model_name} ({best_acc:.4f} accuracy)")
    print("🎯 Training pipeline complete! Check /reports for plots and results.\n")

    # Step 9️⃣ Auto-open the reports folder (cross-platform)
    try:
        print("📂 Opening /reports folder...")
        path = os.path.abspath(REPORT_DIR)

        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":  # macOS
            subprocess.Popen(["open", path])
        else:  # Linux
            subprocess.Popen(["xdg-open", path])

        print("✅ Reports folder opened successfully.")
    except Exception as e:
        print(f"⚠️ Could not open folder automatically: {e}")
