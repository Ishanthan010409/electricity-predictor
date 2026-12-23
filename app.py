import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model.pkl")                 # Colab-la train panna model

st.title("💡 Household Electricity Predictor")
st.write("Enter your household details to predict monthly electricity units (kWh).")

members = st.number_input("Family members", 1, 13, 4)
house = st.selectbox("House type", ["Single House - Single Floor",
    "Single House - Double Floor", "Single House - More than 2 floors", "Flat", "Other"])
area = st.number_input("Floor area (sq.ft)", 100, 9000, 1000)
fridge = st.checkbox("Refrigerator (always on)", value=True)
tv = st.slider("TV hours per day", 0, 24, 4)
wash = st.slider("Washing machine hours per week", 0, 40, 2)
fans = st.slider("Number of fans", 0, 15, 3)
ac = st.slider("Number of ACs", 0, 8, 0)
ac_h = st.slider("AC hours per day (each AC)", 0, 24, 6) if ac > 0 else 0

def predict(hours):                              # model-ku weekly hours thevai, so x 7
    row = pd.DataFrame([{
        "no_of_household_members": members, "type_of_house": house,
        "floor_area": area, "Refrigerator": 168 if fridge else 0,
        "TV": tv * 7, "Washing Machine": wash, "fans": fans,
        "ac_count": ac, "ac_hours": ac * hours * 7}])
    return max(0, model.predict(row)[0])         # minus units varaama

if st.button("Predict"):
    units = predict(ac_h)
    st.success(f"Expected usage: {units:.0f} units per month")
    st.caption("Estimate only. Average error is about 41 units.")
    if ac > 0 and ac_h > 0:
        less = predict(ac_h - 1)
        st.info(f"Tip: 1 hour less AC per day → about {less:.0f} units")
