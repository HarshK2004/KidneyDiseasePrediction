import streamlit as st
import pickle
import numpy as np
from keras.models import load_model

st.title("Chronic Kidney Disease Prediction App")

# ---------------------------
# Load saved preprocessing and model
# ---------------------------
@st.cache_data
def load_scaler_pca():
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("pca.pkl", "rb") as f:
        pca = pickle.load(f)
    return scaler, pca

@st.cache_resource
def load_model_objects():
    # Try to load scikit-learn model
    try:
        with open("classifier.pkl", "rb") as f:
            model_skl = pickle.load(f)
    except FileNotFoundError:
        model_skl = None
    
    # Try to load Keras model
    try:
        model_keras = load_model("classifier.keras")
    except:
        model_keras = None
    
    return model_skl, model_keras

scaler, pca = load_scaler_pca()
model_skl, model_keras = load_model_objects()

# ---------------------------
# Input features
# ---------------------------
st.subheader("Enter patient health attributes:")
# Example: 24 numeric attributes (replace with actual feature names)
features = []
for i in range(1, 25):
    val = st.number_input(f"Feature {i}", value=0.0)
    features.append(val)

X_input = np.array(features).reshape(1, -1)

# ---------------------------
# Preprocess input
# ---------------------------
X_scaled = scaler.transform(X_input)
X_pca = pca.transform(X_scaled)

# ---------------------------
# Predict
# ---------------------------
if st.button("Predict CKD"):
    if model_skl is not None:
        y_pred = model_skl.predict(X_pca)
        st.write(f"Predicted CKD Status (scikit-learn): {y_pred[0]}")
    
    if model_keras is not None:
        y_pred_nn = model_keras.predict(X_pca)
        y_pred_nn_binary = (y_pred_nn > 0.5).astype(int)
        st.write(f"Predicted CKD Status (Neural Network): {y_pred_nn_binary[0][0]}")
    
    if model_skl is None and model_keras is None:
        st.error("No model found. Please ensure classifier.pkl or classifier.keras exists.")
