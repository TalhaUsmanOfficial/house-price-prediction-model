"""
! Created On Tue October 21 7:12 PM 2025

! @author: Talha Usman
! Status: Developer
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from algorithm import (
    min_max_normalize,
    LinearRegressionPI,
    add_bias,
    train_test_split,
    predict_price,
    save_model,
)

data = pd.read_excel("house_price_data.xlsx")
data["Price"] = (
    data["Size"] * 0.03 + data["Bedrooms"] * 5 + np.random.normal(0, 3, 300)
).round(2)
df = data

X = df.drop("Price", axis=1).values
y = df["Price"].values
print(X, y)


X_n, min_vals, max_vals = min_max_normalize(X)
print(X_n)


x_b = add_bias(X_n)
print(x_b)


X_train, X_test, y_train, y_test = train_test_split(x_b, y, train_size=0.7)
print(f"X_train: {X_train}, y_train: {y_train}")
print(f"X_test: {X_test}, y_test: {y_test}")


model = LinearRegressionPI()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(y_pred)
print(f"R2 Score: {model.r2_score(y_test, y_pred)}")
print(f"MSE: {model.mse(y_test, y_pred)}")

plt.scatter(y_test, y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "k--", lw=4)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual Prices vs Predicted Prices")
plt.show()


# Let's Perform Operation on User Inputs
user_input = np.array([800, 2, 5, 1, 0])  # Size(Sqft)  Bedrooms  Age  Story
print(
    f"Predicted Price: {predict_price(model, *user_input, min_vals,max_vals):.2f}Lakh"
)


save_model(model, min_vals, max_vals)
