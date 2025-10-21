"""
! Created On Tue October 21 7:17 PM 2025

! @author: Talha Usman
! Status: Developer
"""

# from algorithm import load_model, predict_price
# import streamlit

# model, min_vals, max_vals = load_model()

# # Now you can predict without retraining
# pred_price = predict_price(model, 800, 2, 5, 1, 0, min_vals, max_vals)
# print(f"Predicted Price: {pred_price:.2f} Lakh")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from algorithm import load_model, predict_price, LinearRegressionPI

st.set_page_config(page_title="🏠 House Price Predictor", layout="centered")

st.title("🏠 House Price Prediction App")
st.markdown("### Enter house details below to predict its price")

# Load model + normalization parameters
model, min_vals, max_vals = load_model("model_params.npz")

# --- Optional: Load data to calculate accuracy (if same file is available)
try:
    df = pd.read_excel("house_price_data.xlsx")
    df["Price"] = (
        df["Size"] * 0.03 + df["Bedrooms"] * 5 + np.random.normal(0, 3, 300)
    ).round(2)

    # Normalize and add bias for test
    X = df.drop("Price", axis=1).values
    y = df["Price"].values
    min_vals_d = np.min(X, axis=0)
    max_vals_d = np.max(X, axis=0)
    norm = max_vals_d - min_vals_d
    norm[norm == 0] = 1
    X_norm = (X - min_vals_d) / norm
    X_bias = np.column_stack([np.ones(X_norm.shape[0]), X_norm])

    # Predictions
    y_pred = model.predict(X_bias)

    # Compute metrics
    r2 = model.r2_score(y, y_pred)
    mse = model.mse(y, y_pred)

    # --- Color-coded performance feedback
    if r2 >= 0.85:
        color = "green"
        perf = "Excellent"
    elif r2 >= 0.6:
        color = "orange"
        perf = "Average"
    else:
        color = "red"
        perf = "Poor"

    st.markdown(
        f"### Model Performance: <span style='color:{color}'>{perf}</span>",
        unsafe_allow_html=True,
    )
    st.write(f"**R² Score:** {r2:.4f}")
    st.write(f"**R² Score %age:** {(r2 * 100):.2f}%")
    st.write(f"**MSE:** {mse:.4f}")

    # --- Scatter Plot
    fig, ax = plt.subplots()
    ax.scatter(y, y_pred, alpha=0.6)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=2)
    ax.set_xlabel("Actual Prices")
    ax.set_ylabel("Predicted Prices")
    ax.set_title("Actual vs Predicted Prices")
    st.pyplot(fig)

except FileNotFoundError:
    st.warning("⚠️ 'house_price_data.xlsx' not found. Skipping accuracy evaluation.")

# --- Input fields
st.markdown("---")
st.header("🔢 Predict a New House Price")

size = st.number_input("Size (in sqft)", min_value=100, max_value=5000, value=1000)
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
age = st.number_input("Age of House (in years)", min_value=0, max_value=100, value=5)
story = st.number_input("Number of Stories", min_value=1, max_value=5, value=1)
furnished = st.selectbox("Is it Furnished?", ["No", "Yes"])
furnished_val = 1 if furnished == "Yes" else 0

if st.button("Predict Price 💰"):
    predicted_price = predict_price(
        model, size, bedrooms, age, story, furnished_val, min_vals, max_vals
    )
    st.success(f"🏡 **Estimated Price:** {predicted_price:.2f} Lakh")
