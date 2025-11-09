"""
models/svm_classifier.py
Implements SVM training with accuracy reporting.
"""

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def train_svm(X_train, y_train, X_test, y_test):
    print("🔹 Training Support Vector Machine...")
    model = SVC(C=10, kernel="rbf", gamma="scale", probability=True, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"✅ SVM Accuracy: {acc:.4f}")
    return model, acc
