import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "Models" / "used_car_price_model.pkl"

model = joblib.load(MODEL_PATH)

st.title("Used Car Sales Price Predictor")

year = st.number_input("Year", min_value=1990, max_value=2025, value=2018)
odometer = st.number_input("Mileage", min_value=0, max_value=300000, value=60000)

manufacturer = st.text_input("Manufacturer", "toyota")
car_model = st.text_input("Model", "camry")

condition = st.selectbox("Condition", ["excellent", "good", "fair", "like new", "new", "salvage", "Unknown"])
cylinders = st.selectbox("Cylinders", ["4 cylinders", "6 cylinders", "8 cylinders", "Unknown"])
fuel = st.selectbox("Fuel", ["gas", "diesel", "hybrid", "electric", "other", "Unknown"])
title_status = st.selectbox("Title Status", ["clean", "rebuilt", "salvage", "lien", "missing", "Unknown"])
transmission = st.selectbox("Transmission", ["automatic", "manual", "other", "Unknown"])
drive = st.selectbox("Drive", ["fwd", "rwd", "4wd", "Unknown"])
car_type = st.selectbox("Type", ["sedan", "SUV", "truck", "coupe", "hatchback", "wagon", "van", "Unknown"])
paint_color = st.selectbox("Paint Color", ["black", "white", "silver", "blue", "red", "grey", "Unknown"])
state = st.text_input("State", "fl")

input_data = pd.DataFrame([{
    "year": year,
    "manufacturer": manufacturer,
    "model": car_model,
    "condition": condition,
    "cylinders": cylinders,
    "fuel": fuel,
    "odometer": odometer,
    "title_status": title_status,
    "transmission": transmission,
    "drive": drive,
    "type": car_type,
    "paint_color": paint_color,
    "state": state
}])

if st.button("Predict Price"):
    prediction = model.predict(input_data)[0]
    st.success(f"Estimated Price: ${prediction:,.2f}")