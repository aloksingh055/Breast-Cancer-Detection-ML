import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

st.title("OncoPredict AI: Breast Cancer Detection")

data = load_breast_cancer()
model = RandomForestClassifier(random_state=42, class_weight="balanced")
model.fit(data.data, data.target)

st.write("Enter Tumor Features to Check:")
f1 = st.number_input("Mean Radius", value=14.0)
f2 = st.number_input("Mean Texture", value=20.0)

if st.button("Predict Diagnostic"):
    input_data = np.full((1, 30), data.data.mean(axis=0))
    input_data[0][0] = f1
    input_data[0][1] = f2
    pred = model.predict(input_data)
    res = "Benign (Normal/Safe)" if pred[0] == 1 else "Malignant (Cancerous/Risk)"
    st.success(f"Result: {res}")
