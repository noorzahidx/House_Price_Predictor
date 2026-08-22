"""Prediction page."""
import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Predict", page_icon="🔮", layout="centered")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, "models", "house_price_model.joblib")


@st.cache_resource
def load_artifacts(path):
    return joblib.load(path)


if not os.path.exists(MODEL_PATH):
    st.error("Model file not found.")
    st.info(f"The app looked here:\n\n`{MODEL_PATH}`")
    st.write("Run the notebook so it saves the model into the `models/` folder.")
    st.stop()

art = load_artifacts(MODEL_PATH)
point_model = art["point_model"]
q_low = art["q_low"]
q_high = art["q_high"]
features = art["features_full"]
encoders = art["encoders"]
ppsf_map = art["ppsf_map"]
global_ppsf = art["global_ppsf"]
cluster_map = art["cluster_map"]

st.title("🔮 Predict a house price")
st.caption("Enter a home's details to get an estimated price and a 90% confidence range.")

col1, col2 = st.columns(2)
with col1:
    bed = st.number_input("Bedrooms", min_value=0, max_value=20, value=3)
    bath = st.number_input("Bathrooms", min_value=0, max_value=20, value=2)
with col2:
    house_size = st.number_input("House size (sq ft)", min_value=100, max_value=20000, value=1800)
    acre_lot = st.number_input("Lot size (acres)", min_value=0.0, max_value=100.0, value=0.25, step=0.05)

zip_code = st.text_input("ZIP code", value="")
city = st.text_input("City", value="")


def to_zip(z):
    try:
        return int(float(z))
    except (ValueError, TypeError):
        return None


def build_feature_row():
    row = {"bed": bed, "bath": bath, "acre_lot": acre_lot, "house_size": house_size}
    z = to_zip(zip_code)
    if "avg_zip_code" in features:
        m = encoders.get("zip_code", {})
        row["avg_zip_code"] = m.get("mapping", {}).get(z, m.get("global_mean", 0.0)) if z is not None else m.get("global_mean", 0.0)
    if "avg_city" in features:
        m = encoders.get("city", {})
        row["avg_city"] = m.get("mapping", {}).get(city.strip(), m.get("global_mean", 0.0)) if city.strip() else m.get("global_mean", 0.0)
    if "ppsf_zip" in features:
        row["ppsf_zip"] = ppsf_map.get(z, global_ppsf) if z is not None else global_ppsf
    if "cluster" in features:
        row["cluster"] = cluster_map.get(z, -1) if z is not None else -1
    return pd.DataFrame([[row.get(f, 0) for f in features]], columns=features)


if st.button("Predict price", type="primary"):
    X = build_feature_row()
    point = np.expm1(point_model.predict(X))[0]
    lo = np.expm1(q_low.predict(X))[0]
    hi = np.expm1(q_high.predict(X))[0]
    lo, hi = min(lo, hi), max(lo, hi)

    st.metric("Estimated price", f"${point:,.0f}")
    st.write("**90% confidence range:** " + f"${lo:,.0f} to ${hi:,.0f}")
    st.caption(
        "The range comes from quantile-regression models (5th and 95th percentile). "
        "A wider range means the model is less certain for this kind of home or area."
    )