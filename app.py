
import streamlit as st
import joblib
import pandas as pd

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="AirSense | Air Quality",
    page_icon="🌿",
    layout="wide"
)

# ==========================================
# LOAD ML MODEL
# ==========================================
@st.cache_resource
def load_model():
    return joblib.load("aqi_random_forest_model.pkl")

model_bundle = load_model()

model = model_bundle["model"]
feature_columns = model_bundle["feature_columns"]
categorical_columns = model_bundle["categorical_columns"]

# ==========================================
# CUSTOM STYLING
# ==========================================
st.markdown("""
<style>

.stApp {
    background-color: #F5F7F2;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

[data-testid="stSidebar"] {
    background-color: #E5EDE4;
}

h1, h2, h3 {
    color: #244B38 !important;
}

p {
    color: #56685A;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E0E7DD;
    padding: 22px;
    border-radius: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #758276;
}

div[data-testid="stMetricValue"] {
    color: #244B38;
}

.stButton button {
    background-color: #285640;
    color: white;
    border-radius: 10px;
    border: none;
}

.stButton button:hover {
    background-color: #376D50;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:

    st.title("🌿 AirSense")
    st.caption("Environmental Intelligence")

    st.divider()

    st.subheader("Navigation")

    st.write("🏠 Overview")
    st.write("🔮 AQI Prediction")
    st.write("📊 Explore Data")
    st.write("ℹ️ About Project")

    st.divider()

    st.caption("MACHINE LEARNING PROJECT")
    st.write("Understanding the air we breathe.")

# ==========================================
# HEADER
# ==========================================
st.caption("ENVIRONMENTAL ANALYTICS")

st.title("Air Quality Dashboard")

st.write(
    "Understand the air around you. "
    "Make informed decisions."
)

# ==========================================
# WELCOME SECTION
# ==========================================
with st.container(border=True):

    st.subheader("🌱 Your environment, decoded.")

    st.write(
        "Explore air pollution patterns and use machine learning "
        "to estimate Air Quality Index values from environmental "
        "and pollutant measurements."
    )

    st.info(
        "AirSense uses a trained Random Forest machine learning "
        "model to estimate AQI from the information you provide."
    )

# ==========================================
# MODEL OVERVIEW
# ==========================================
st.write("")
st.subheader("Model Overview")

st.caption("A quick look at the machine learning model powering AirSense.")

col1, col2, col3 = st.columns(3, gap="large")

with col1:
    st.metric("Model Used", "Random Forest")

with col2:
    st.metric("R² Score", "0.9531")

with col3:
    st.metric("Prediction Type", "AQI Estimation")

# ==========================================
# AQI PREDICTION FORM
# ==========================================
st.write("")
st.subheader("🔮 AQI Prediction")

st.write(
    "Enter pollutant and environmental information "
    "to estimate the Air Quality Index."
)

with st.container(border=True):

    with st.form("aqi_prediction_form"):

        # LOCATION
        st.markdown("### 📍 Location")

        city = st.text_input(
            "City Name",
            placeholder="Enter city name"
        )

        col1, col2 = st.columns(2)

        with col1:
            latitude = st.number_input(
                "Latitude",
                value=28.6100,
                format="%.4f"
            )

        with col2:
            longitude = st.number_input(
                "Longitude",
                value=77.2000,
                format="%.4f"
            )

        # POLLUTANT
        st.markdown("### 🌫️ Pollutant Information")

        pollutant_id = st.selectbox(
            "Select Pollutant",
            ["PM2.5", "PM10", "NO2", "SO2", "CO", "OZONE", "NH3"]
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            pollutant_min = st.number_input(
                "Minimum Concentration",
                min_value=0.0,
                value=0.0
            )

        with col2:
            pollutant_max = st.number_input(
                "Maximum Concentration",
                min_value=0.0,
                value=0.0
            )

        with col3:
            pollutant_avg = st.number_input(
                "Average Concentration",
                min_value=0.0,
                value=0.0
            )

        # WEATHER
        st.markdown("### 🌤️ Environmental Conditions")

        col1, col2, col3 = st.columns(3)

        with col1:
            temperature = st.number_input(
                "Temperature (°C)",
                value=25.0
            )

        with col2:
            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=50.0
            )

        with col3:
            wind_speed = st.number_input(
                "Wind Speed (km/h)",
                min_value=0.0,
                value=10.0
            )

        # DATE AND TIME
        st.markdown("### 📅 Date & Time")

        col1, col2 = st.columns(2)

        with col1:
            selected_date = st.date_input("Date")

        with col2:
            selected_hour = st.slider(
                "Hour",
                min_value=0,
                max_value=23,
                value=12
            )

        selected_season = st.selectbox(
            "Season",
            ["Summer", "Winter", "Spring", "Autumn"]
        )

        # SUBMIT
        predict_button = st.form_submit_button(
            "🔮 Predict AQI",
            use_container_width=True
        )

# ==========================================
# PREDICTION LOGIC
# ==========================================
if predict_button:

    # INPUT VALIDATION
    if not city.strip():

        st.error("Please enter a city name.")

    elif pollutant_min > pollutant_avg or pollutant_avg > pollutant_max:

        st.error(
            "Invalid pollutant values. Average concentration "
            "must be between the minimum and maximum values."
        )

    else:

        # DATE FEATURES
        selected_datetime = pd.to_datetime(selected_date)

        # COLLECT USER INPUT
        input_data = {
            "city": city.strip(),
            "latitude": latitude,
            "longitude": longitude,
            "pollutant_id": pollutant_id,
            "pollutant_min": pollutant_min,
            "pollutant_max": pollutant_max,
            "pollutant_avg": pollutant_avg,
            "Temperature_C": temperature,
            "Humidity_%": humidity,
            "Wind_Speed_kmh": wind_speed,
            "Year": selected_datetime.year,
            "Month": selected_datetime.month,
            "Day": selected_datetime.day,
            "Hour": selected_hour,
            "Day_of_Week": selected_datetime.weekday(),
            "Season": selected_season
        }

        # CONVERT TO DATAFRAME
        input_df = pd.DataFrame([input_data])

        # ENCODE CATEGORICAL FEATURES
        input_encoded = pd.get_dummies(
            input_df,
            columns=categorical_columns
        )

        # ALIGN FEATURES WITH TRAINING DATA
        input_encoded = input_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # MODEL PREDICTION
        predicted_aqi = model.predict(input_encoded)[0]
        predicted_aqi = round(float(predicted_aqi), 2)

        # ==========================================
        # AQI CATEGORY
        # ==========================================
        if predicted_aqi <= 50:
            aqi_category = "Good"
            description = "Air quality is satisfactory."

        elif predicted_aqi <= 100:
            aqi_category = "Moderate"
            description = "Air quality is acceptable for most people."

        elif predicted_aqi <= 150:
            aqi_category = "Unhealthy for Sensitive Groups"
            description = "Sensitive individuals may experience health effects."

        elif predicted_aqi <= 200:
            aqi_category = "Unhealthy"
            description = "Everyone may begin to experience health effects."

        elif predicted_aqi <= 300:
            aqi_category = "Very Unhealthy"
            description = "Health alert: increased risk of health effects."

        else:
            aqi_category = "Hazardous"
            description = "Health warning: serious health effects are possible."

        # ==========================================
        # DISPLAY RESULT
        # ==========================================
        st.divider()

        st.subheader("🌿 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Predicted AQI",
                value=predicted_aqi
            )

        with col2:
            st.metric(
                label="Air Quality Category",
                value=aqi_category
            )

        st.info(description)

        st.caption(
            "This is a machine-learning estimate for the selected pollutant, "
            "not a live measurement or combined city AQI."
        )

# ==========================================
# FOOTER
# ==========================================
st.write("")
st.divider()

st.caption(
    "AirSense | Machine Learning Based Air Quality Prediction"
)
