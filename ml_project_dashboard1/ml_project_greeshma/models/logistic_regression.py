"""
models/logistic_regression.py
Implements Logistic Regression training and evaluation.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_logistic_regression(X_train, y_train, X_test, y_test):
    print("🔹 Training Logistic Regression...")
    model = LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="multinomial", random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"✅ Logistic Regression Accuracy: {acc:.4f}")
    return model, acc
