"""Graphs page: shows plot images saved into app/assets/."""
import os
import streamlit as st

st.set_page_config(page_title="Graphs", page_icon="📊", layout="centered")

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")

st.title("📊 Analysis & results")
st.caption("Key plots from the modelling notebook.")

GRAPHS = [
    ("price_distribution.png", "Price before and after the log transform"),
    ("correlation.png", "Correlation of features with log price"),
    ("priceByState.png", "Median price by state (top 15) — location dominates"),
    ("ModelComparison.png", "Model comparison by RMSE (lower is better)"),
    ("PredictionRange.png", "Calibrated 90% prediction range vs actual price"),
    ("FeatureImportance.png", "Which features the best model relies on"),
    ("AvgErrorByPrice.png", "Average error by price range — the model is more accurate for cheaper homes"),
    ("PriceVsHouseSize.png", "Price vs house size (sq ft) — the model captures the trend"),
]

shown = 0
for filename, caption in GRAPHS:
    path = os.path.join(ASSETS_DIR, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
        st.write("")  # spacing
        shown += 1

if shown == 0:
    st.warning(
        "No graph images found yet. Save your plots as PNG files into the "
        "`app/assets/` folder using the names listed in this page's code "
        "(e.g. `price_distribution.png`), then refresh."
    )
    st.write("Expected file names:")
    for filename, caption in GRAPHS:
        st.write(f"- `{filename}` — {caption}")