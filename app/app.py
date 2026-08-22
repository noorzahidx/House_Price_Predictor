
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

st.title("🏠 House Price Prediction with a Confidence Range")
st.caption("Author — Noor Zahid, BS Data Science, COMSATS University Islamabad")

st.markdown(
    """
    ### The problem
    Most house-price tools give a single number with no sense of how much to trust it.
    An over-confident estimate can mislead buyers, sellers, and lenders.

    ### What this project does
    It predicts a US house price **and** gives a calibrated 90% price range, so every
    estimate comes with a measure of confidence — not just a point value.

    ### How it works
    - **Location features:** average price per zip and city, price per square foot, and
      neighborhood clusters — all learned from training data only (no leakage).
    - **Models:** Ridge, Random Forest, and LightGBM baselines; the best is LightGBM.
    - **Confidence range:** two extra quantile models predict the 5th and 95th percentile,
      giving a 90% range checked with PICP and MIW.

    ### Explore
    Use the sidebar to open:
    - **Predict** — enter a home's details and get a price + range.
    - **Graphs** — the analysis plots from the notebook.
    """
)

st.info("👈 Pick a page from the sidebar to get started.")