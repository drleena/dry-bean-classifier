import streamlit as st
import pandas as pd
import joblib

# Load saved objects
model = joblib.load("bean_classifier.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

st.title("🌱 Dry Bean Type Classifier")

st.write(
    "Enter the physical characteristics of a bean "
    "to predict its class."
)

# Input fields

Area = st.number_input("Area", value=10000.0)
Perimeter = st.number_input("Perimeter", value=400.0)
MajorAxisLength = st.number_input("Major Axis Length", value=200.0)
MinorAxisLength = st.number_input("Minor Axis Length", value=100.0)
AspectRation = st.number_input("Aspect Ratio", value=1.5)
Eccentricity = st.number_input("Eccentricity", value=0.7)
ConvexArea = st.number_input("Convex Area", value=11000.0)
EquivDiameter = st.number_input("Equivalent Diameter", value=120.0)
Extent = st.number_input("Extent", value=0.75)
Solidity = st.number_input("Solidity", value=0.98)
roundness = st.number_input("Roundness", value=0.85)
Compactness = st.number_input("Compactness", value=0.80)
ShapeFactor1 = st.number_input("Shape Factor 1", value=0.005)
ShapeFactor2 = st.number_input("Shape Factor 2", value=0.002)
ShapeFactor3 = st.number_input("Shape Factor 3", value=0.65)
ShapeFactor4 = st.number_input("Shape Factor 4", value=0.99)

if st.button("Predict Bean Type"):

    input_data = pd.DataFrame([[
        Area,
        Perimeter,
        MajorAxisLength,
        MinorAxisLength,
        AspectRation,
        Eccentricity,
        ConvexArea,
        EquivDiameter,
        Extent,
        Solidity,
        roundness,
        Compactness,
        ShapeFactor1,
        ShapeFactor2,
        ShapeFactor3,
        ShapeFactor4
    ]],
    columns=[
        'Area',
        'Perimeter',
        'MajorAxisLength',
        'MinorAxisLength',
        'AspectRation',
        'Eccentricity',
        'ConvexArea',
        'EquivDiameter',
        'Extent',
        'Solidity',
        'roundness',
        'Compactness',
        'ShapeFactor1',
        'ShapeFactor2',
        'ShapeFactor3',
        'ShapeFactor4'
    ])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    bean_class = label_encoder.inverse_transform(prediction)

    st.success(f"Predicted Bean Type: {bean_class[0]}")