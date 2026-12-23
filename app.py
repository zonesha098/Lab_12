
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bike Rental Demand Predictor",
    page_icon="🚲",
    layout="centered"
)

st.title("🚲 Bike Rental Demand Prediction")
st.subheader("Rental Estimate and Capacity Alert System")

st.write(
    "This website helps bicycle rental operators estimate "
    "hourly rental demand and identify when demand may reach "
    "100 or more rentals."
)

st.info(
    "Capacity threshold: 100 rentals per hour. "
    "The alert is a planning warning, not a guarantee."
)

# ==========================================
# 2. LOAD SAVED MODELS
# ==========================================

@st.cache_resource
def load_models():
    return joblib.load("model/models.joblib")

saved_data = load_models()

regression_model = saved_data["regression_model"]
classifier_model = saved_data["classifier_model"]

features = saved_data["features"]
cutoff = saved_data["cutoff"]

regression_name = saved_data["regression_model_name"]
classifier_name = saved_data["classifier_model_name"]

# ==========================================
# 3. USER INPUT FORM
# ==========================================

st.header("Enter Hourly Conditions")

st.write(
    "Enter the expected time, weather and seasonal "
    "conditions for the hour you want to predict."
)

with st.form("prediction_form"):

    st.subheader("Time and Calendar Information")

    col1, col2 = st.columns(2)

    with col1:
        season = st.selectbox(
            "Season",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Spring",
                2: "Summer",
                3: "Fall",
                4: "Winter"
            }[x]
        )

        year = st.selectbox(
            "Year",
            [0, 1],
            format_func=lambda x: {
                0: "2011",
                1: "2012"
            }[x]
        )

        month = st.number_input(
            "Month (1-12)",
            min_value=1,
            max_value=12,
            value=6,
            step=1
        )

        hour = st.number_input(
            "Hour (0-23)",
            min_value=0,
            max_value=23,
            value=17,
            step=1
        )

        weekday = st.selectbox(
            "Weekday (0=Sunday, 6=Saturday)",
            list(range(7))
        )

    with col2:
        holiday = st.selectbox(
            "Holiday",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        workingday = st.selectbox(
            "Working Day",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        weathersit = st.selectbox(
            "Weather Situation",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Clear / Few Clouds",
                2: "Mist / Cloudy",
                3: "Light Rain / Snow",
                4: "Heavy Rain / Snow"
            }[x]
        )

    st.subheader("Weather Measurements")

    st.caption(
        "Temperature, feeling temperature, humidity and windspeed "
        "are normalized dataset values between 0 and 1, "
        "not actual physical measurements."
    )

    col3, col4 = st.columns(2)

    with col3:
        temp = st.number_input(
            "Temperature (normalized, 0-1)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

        atemp = st.number_input(
            "Feeling Temperature (normalized, 0-1)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

    with col4:
        hum = st.number_input(
            "Humidity (normalized, 0-1)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

        windspeed = st.number_input(
            "Windspeed (normalized, 0-1)",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.01
        )

    submitted = st.form_submit_button(
        "Predict Rental Demand",
        use_container_width=True
    )

# ==========================================
# 4. MAKE PREDICTIONS
# ==========================================

if submitted:

    input_values = {
        "season": season,
        "yr": year,
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weathersit,
        "temp": temp,
        "atemp": atemp,
        "hum": hum,
        "windspeed": windspeed
    }

    input_df = pd.DataFrame(
        [input_values],
        columns=features
    )

    # Additional validation
    if input_df.isna().any().any():
        st.error("Please complete all input fields.")

    elif not input_df.select_dtypes(
        include="number"
    ).notna().all().all():
        st.error("Please enter valid numeric values.")

    else:

        # Regression prediction
        predicted_rentals = regression_model.predict(
            input_df
        )[0]

        predicted_rentals = max(0, predicted_rentals)

        # Classification prediction
        alert_prediction = classifier_model.predict(
            input_df
        )[0]

        st.divider()

        st.header("Prediction Results")

        st.subheader("1. Estimated Rental Quantity")

        st.metric(
            label="Predicted Rentals per Hour",
            value=f"{predicted_rentals:.2f} bikes"
        )

        st.caption(
            f"Regression Model: {regression_name}"
        )

        st.subheader("2. Capacity Alert")

        if alert_prediction == 1:

            st.error(
                f"HIGH DEMAND ALERT: Demand is predicted "
                f"to reach or exceed {cutoff} rentals."
            )

        else:

            st.success(
                f"NO HIGH DEMAND ALERT: Demand is predicted "
                f"to remain below {cutoff} rentals."
            )

        st.caption(
            f"Classification Model: {classifier_name}"
        )

        st.divider()

        st.subheader("3. Interpretation")

        if (predicted_rentals >= cutoff) != (alert_prediction == 1):

            st.warning(
                "The numerical estimate and classification alert "
                "disagree. These models learned different objectives. "
                "Check current rental activity and available bicycles "
                "before making a decision."
            )

        else:

            st.info(
                "Both models give consistent results. "
                "Still check actual rental activity before acting."
            )

        st.subheader("4. Model Limitation")

        st.write(
            "The models were trained using historical bicycle "
            "rental data from Washington, D.C. (2011-2012). "
            "Current demand may differ because of changes in "
            "weather, transport patterns, events and customer behavior."
        )

        st.write(
            "The classification model prioritizes recall, "
            "so it may generate unnecessary high-demand alerts."
        )

        st.subheader("5. User Recommendation")

        st.write(
            "Check current bicycle availability and recent rental "
            "activity before arranging additional bicycles."
        )
