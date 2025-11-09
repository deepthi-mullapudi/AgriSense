#################################################################
# 1. Custom Linear Regression (using Normal Equation)
#################################################################

import numpy as np

class CustomLinearRegressionGD:
    """
    Implements Linear Regression using Gradient Descent.
    
    This is an iterative approach to finding the best weights.
    """
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        """
        Initializes the model.
        
        Args:
            learning_rate (float): The size of the step to take on each iteration.
            n_iterations (int): How many times to update the weights.
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None  # Will store (w1, w2, ... wn)
        self.bias = None     # Will store w0 (the intercept)

    def fit(self, X, y):
        """
        Fits the model to the training data.
        
        Args:
            X (np.array): Training features, shape (n_samples, n_features)
            y (np.array): Target values, shape (n_samples,)
        """
        n_samples, n_features = X.shape
        
        # 1. Initialize weights and bias
        # We start by "guessing" that all weights are 0
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # 2. Perform Gradient Descent
        for _ in range(self.n_iterations):
            # Calculate current predictions
            # y_pred = (X * weights) + bias
            y_pred = np.dot(X, self.weights) + self.bias
            
            # Calculate the error (residuals)
            error = y_pred - y
            
            # Calculate the gradients
            # This is the derivative of the MSE cost function
            # Gradient for weights: (2/m) * X^T * (error)
            dw = (1 / n_samples) * np.dot(X.T, error)
            
            # Gradient for bias: (2/m) * sum(error)
            db = (1 / n_samples) * np.sum(error)
            
            # 3. Update weights and bias
            # Move in the opposite direction of the gradient
            self.weights = self.weights - self.learning_rate * dw
            self.bias = self.bias - self.learning_rate * db

    def predict(self, X):
        """
        Makes predictions on new data.
        
        Args:
            X (np.array): Features to predict on, shape (n_samples, n_features)
            
        Returns:
            np.array: Predictions, shape (n_samples,)
        """
        if self.weights is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
            
        # Predict: y_pred = (X * weights) + bias
        return np.dot(X, self.weights) + self.bias


#######################################