import streamlit as st
import joblib
import numpy as np
st.set_page_config(
    page_title="Bike Demand Predictor",
    page_icon="🚲",
    layout="wide"
)
col1, col2 = st.columns(2)

# load trained model
model = joblib.load("bike_model.pkl")


st.title("Bike Demand Prediction")

st.markdown(
"""
This app predicts bike rental demand based on weather and time conditions.
"""
)

st.write("Enter the conditions to predict bike demand")

# Season
season_name = st.selectbox("Season", ["Spring", "Summer", "Fall", "Winter"])

season_map = {
    "Spring":1,
    "Summer":2,
    "Fall":3,
    "Winter":4
}

season = season_map[season_name]


# Year
year_name = st.selectbox("Year", ["2011", "2012"])
yr = 0 if year_name == "2011" else 1


# Month
mnth = st.slider("Month", 1, 12, 6)


# Hour
hr = st.slider("Hour", 0, 23, 12)


# Holiday
holiday_name = st.selectbox("Holiday", ["No", "Yes"])
holiday = 1 if holiday_name == "Yes" else 0


# Weekday
weekday_name = st.selectbox(
    "Weekday",
    ["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"]
)

weekday_map = {
    "Sunday":0,
    "Monday":1,
    "Tuesday":2,
    "Wednesday":3,
    "Thursday":4,
    "Friday":5,
    "Saturday":6
}

weekday = weekday_map[weekday_name]


# Working Day
workingday_name = st.selectbox("Working Day", ["No", "Yes"])
workingday = 1 if workingday_name == "Yes" else 0


# Weather
weather_name = st.selectbox(
    "Weather",
    ["Clear", "Mist", "Light Snow/Rain", "Heavy Rain"]
)

weather_map = {
    "Clear":1,
    "Mist":2,
    "Light Snow/Rain":3,
    "Heavy Rain":4
}

weathersit = weather_map[weather_name]

temp_c = st.slider("Temperature (°C)", 0, 40, 20)
atemp_c = st.slider("Feels Like Temperature (°C)", 0, 50, 22)

# convert to dataset scale
temp = temp_c / 41
atemp = atemp_c / 50
hum_percent = st.slider("Humidity (%)", 0, 100, 60)
windspeed_kmh = st.slider("Wind Speed (km/h)", 0, 60, 10)

hum = hum_percent / 100
windspeed = windspeed_kmh / 67

if st.button("Predict Bike Demand"):

    features = np.array([[season,yr,mnth,hr,holiday,weekday,workingday,weathersit,temp,atemp,hum,windspeed]])

    prediction = model.predict(features)

    st.metric("Predicted Bike Rentals", int(prediction[0]))

    import pandas as pd

    chart_data = pd.DataFrame({
        "Prediction":[prediction[0]]
    })

    st.bar_chart(chart_data)

    features_names = [
        "season","year","month","hour","holiday",
        "weekday","workingday","weather",
        "temp","atemp","humidity","windspeed"
    ]

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature":features_names,
        "Importance":importance
    })

    st.subheader("Feature Importance")
    st.bar_chart(importance_df.set_index("Feature"))