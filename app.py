import pandas as pd
import streamlit as st

import model_utils

st.set_page_config(page_title="Vehicle Maintenance Predictor", page_icon="🚗", layout="wide")


@st.cache_data
def get_data() -> pd.DataFrame:
    return model_utils.load_data()


@st.cache_resource(show_spinner=False)
def get_bundle() -> dict:
    return model_utils.load_or_train()


df = get_data()

# First run trains the models (about a minute); afterwards the saved model loads instantly.
with st.spinner("Preparing the model for the first time... this can take about a minute."):
    bundle = get_bundle()
model = bundle["model"]

st.title("🚗 Vehicle Maintenance Predictor")
st.caption(f"Predicts whether a vehicle needs maintenance • Model: **{bundle['best_name']}**")

tab_predict, tab_model, tab_data = st.tabs(["🔮 Predict", "📊 Model Performance", "🗂️ Dataset"])

# ---------------------------------------------------------------- Predict
with tab_predict:
    st.subheader("Enter vehicle details")

    def cat_options(col):
        return sorted(df[col].unique().tolist())

    def num_input(label, col, step, default=None, is_int=False):
        lo, hi = df[col].min(), df[col].max()
        default = df[col].median() if default is None else default
        if is_int:
            return st.number_input(label, int(lo), int(hi), int(default), step=int(step))
        return st.number_input(label, float(lo), float(hi), float(default), step=float(step))

    with st.form("vehicle_form"):
        st.markdown("**General**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            vehicle_model = st.selectbox("Vehicle type", cat_options("Vehicle_Model"))
            fuel_type = st.selectbox("Fuel type", cat_options("Fuel_Type"))
        with c2:
            transmission = st.selectbox("Transmission", cat_options("Transmission_Type"))
            owner_type = st.selectbox("Owner type", cat_options("Owner_Type"))
        with c3:
            age = num_input("Vehicle age (years)", "Vehicle_Age_Years", 1, is_int=True)
            engine_size = num_input("Engine size (L)", "Engine_Size_L", 0.1)
        with c4:
            mileage = num_input("Mileage (km)", "Mileage_km", 1000, is_int=True)
            fuel_eff = num_input("Fuel efficiency (km/L)", "Fuel_Efficiency_km_per_L", 0.5)

        st.markdown("**Service history**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            months_since = num_input("Months since last service", "Months_Since_Last_Service", 1, is_int=True)
        with c2:
            annual_services = num_input("Annual service count", "Annual_Service_Count", 1, is_int=True)
        with c3:
            service_history = num_input("Total service history count", "Service_History_Count", 1, is_int=True)
        with c4:
            issues = num_input("Reported issues (last 6 months)", "Reported_Issues_Last_6M", 1, is_int=True)

        st.markdown("**Condition**")
        c1, c2, c3 = st.columns(3)
        with c1:
            brake_wear = num_input("Brake wear (%)", "Brake_Wear_Percent", 1.0)
            tire_tread = num_input("Tire tread depth (mm)", "Tire_Tread_Depth_mm", 0.1)
        with c2:
            battery_age = num_input("Battery age (months)", "Battery_Age_Months", 1, is_int=True)
            accidents = num_input("Accidents (last 3 years)", "Accidents_Last_3Y", 1, is_int=True)
        with c3:
            engine_temp = num_input("Engine temperature (°C)", "Engine_Temperature_C", 1.0)
            oil_pressure = num_input("Oil pressure (bar)", "Oil_Pressure_bar", 0.1)

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        new_vehicle = pd.DataFrame([{
            "Vehicle_Model": vehicle_model,
            "Vehicle_Age_Years": age,
            "Mileage_km": mileage,
            "Engine_Size_L": engine_size,
            "Fuel_Type": fuel_type,
            "Transmission_Type": transmission,
            "Owner_Type": owner_type,
            "Months_Since_Last_Service": months_since,
            "Annual_Service_Count": annual_services,
            "Brake_Wear_Percent": brake_wear,
            "Tire_Tread_Depth_mm": tire_tread,
            "Battery_Age_Months": battery_age,
            "Engine_Temperature_C": engine_temp,
            "Oil_Pressure_bar": oil_pressure,
            "Reported_Issues_Last_6M": issues,
            "Accidents_Last_3Y": accidents,
            "Service_History_Count": service_history,
            "Fuel_Efficiency_km_per_L": fuel_eff,
        }])

        prob = float(model.predict_proba(new_vehicle)[0, 1])
        needs_maintenance = prob >= 0.5

        st.divider()
        left, right = st.columns([2, 1])
        with left:
            if needs_maintenance:
                st.error("### 🔧 Maintenance Required")
            else:
                st.success("### ✅ No Maintenance Required")
        with right:
            st.metric("Probability maintenance is required", f"{prob:.1%}")
        st.progress(prob)

# ------------------------------------------------------- Model performance
with tab_model:
    st.subheader("Model comparison (20% hold-out test set)")
    st.dataframe(bundle["metrics"].round(3), hide_index=True)
    st.info(f"Best model (highest 5-fold CV accuracy): **{bundle['best_name']}**")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Confusion matrix – {bundle['best_name']}**")
        cm = pd.DataFrame(
            bundle["confusion"],
            index=["Actual: No", "Actual: Yes"],
            columns=["Predicted: No", "Predicted: Yes"],
        )
        st.dataframe(cm)
    with c2:
        st.markdown("**Top 15 important features**")
        top = bundle["importance"].head(15).set_index("Feature")
        st.bar_chart(top, horizontal=True)

# ------------------------------------------------------------------ Dataset
with tab_data:
    st.subheader("Dataset overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{df.shape[0]:,}")
    m2.metric("Columns", df.shape[1])
    m3.metric("Maintenance required", f"{df['Maintenance_Required'].mean():.1%}")

    st.markdown("**Sample rows**")
    st.dataframe(df.head(50))

    st.markdown("**Maintenance_Required distribution**")
    st.bar_chart(df["Maintenance_Required"].map({0: "No (0)", 1: "Yes (1)"}).value_counts())

    st.markdown("**Statistical summary**")
    st.dataframe(df.describe().T)
