import streamlit as st
import joblib
import pandas as pd
model = joblib.load("house_predictor_model.pkl")

st.title("Bengluru House Price Pridiction")

st.write("Enter house details")


#user Inputes
location = st.text_input("Location")
total_sqft = st.number_input("Total Square Feet", min_value=0.0)
bath = st.number_input("Number of Bathrooms", min_value=0)
bhk = st.number_input("Number of BHK", min_value=0)

if st.button("Predict Price"):
    
    input_data = pd.DataFrame([[location, total_sqft, bath, bhk]],
                              columns=["location", "total_sqft", "bath", "bhk"])
    
    prediction = model.predict(input_data)

    st.success(f"Estimated Price: ₹ {prediction[0]:,.2f}")