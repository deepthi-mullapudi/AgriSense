"""
utils/evaluator.py
Evaluates model performance and saves reports.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os

def evaluate_model(name, model, X_test, y_test, encoder, output_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)

    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, target_names=encoder.classes_)

    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=encoder.classes_, yticklabels=encoder.classes_)
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{name.lower()}_confusion_matrix.png"))
    plt.close()

    with open(os.path.join(output_dir, f"{name}_report.txt"), "w") as f:
        f.write(report)

    print(f"✅ Evaluation for {name} saved in /reports\n")
