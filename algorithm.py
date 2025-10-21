"""
! Created On Tue October 21 7:18 PM 2025

! @author: Talha Usman
! Status: Developer
"""

import numpy as np


def min_max_normalize(matrix):
    min_vals = np.min(matrix, axis=0)
    max_vals = np.max(matrix, axis=0)
    norm = max_vals - min_vals
    # Check whether the number is zero or not
    norm[norm == 0] = 1
    return (matrix - min_vals) / norm, min_vals, max_vals


def add_bias(X):
    return np.column_stack([np.ones(X.shape[0]), X])


def train_test_split(X, y, train_size=0.7):
    X_train = X[: int(X.shape[0] * train_size)]
    y_train = y[: int(y.shape[0] * train_size)]
    X_test = X[int(X.shape[0] * train_size) :]
    y_test = y[int(y.shape[0] * train_size) :]
    return X_train, X_test, y_train, y_test


class LinearRegressionPI:
    def __init__(self):
        self.theta = None

    def fit(self, X, y):
        X_pinv = np.linalg.pinv(X)
        self.theta = X_pinv @ y

    def predict(self, X):
        return X @ self.theta

    def r2_score(self, y_true, y_pred):
        rss = np.sum((y_true - y_pred) ** 2)
        tss = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (rss / tss)

    def mse(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)


def predict_price(model, size, bedrooms, age, story, furnished, min_vals, max_vals):
    # User input
    input_data = np.array([[size, bedrooms, age, story, furnished]])
    # Normalize using training data
    norm = max_vals - min_vals
    norm[norm == 0] = 1
    normalized_input = (input_data - min_vals) / norm

    # Add bias
    input_with_bias = add_bias(normalized_input.reshape(1, -1))

    # Predict
    predicted_price = model.predict(input_with_bias)[0]
    return predicted_price


def save_model(model, min_vals, max_vals, filename="model_params.npz"):
    np.savez(filename, theta=model.theta, min_vals=min_vals, max_vals=max_vals)
    print(f"Model parameters saved to {filename}")


def load_model(filename="model_params.npz"):
    data = np.load(filename)
    model = LinearRegressionPI()
    model.theta = data["theta"]
    min_vals = data["min_vals"]
    max_vals = data["max_vals"]
    return model, min_vals, max_vals
