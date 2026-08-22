# House Price Prediction with Calibrated Uncertainty Intervals

Predicts US house prices from property and location attributes **and** reports a
calibrated 90% price range, so the estimate carries a usable measure of confidence —
the gap left open by prior work, which reports only a single point price.

Author — Noor Zahid (AIMLB01-2842), BS Data Science, COMSATS University Islamabad.

## What's inside
- `notebooks/house_price_prediction.ipynb` — full pipeline: preprocessing (every step justified), EDA, three baselines (Ridge, Random Forest, LightGBM), location feature engineering, quantile-regression prediction intervals, evaluation, and error analysis.
- `app/app.py` — Streamlit app that loads the trained model and returns a price + 90% interval.
- `paper/` — IEEE research paper (`.tex` source and compiled `.pdf`).
- `models/` — trained model artifacts (created when you run the notebook).
- `requirements.txt` — pinned dependencies.

## Dataset
USA Real Estate Dataset (realtor.com listings), ~2.2M rows.
Download from Kaggle: https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset

1. Download the CSV from the link above (requires a free Kaggle account).
2. Place it in the `data/` folder.
3. Update `DATA_PATH` at the top of section 1 in the notebook to match the filename.

## Setup
```bash
python -m venv venv
source venv/bin/activate        
pip install -r requirements.txt
```

## Run the analysis
```bash
jupyter notebook notebooks/house_price_prediction.ipynb
```
Run all cells top to bottom. This trains the models and saves
`models/house_price_model.joblib`.

## Run the app
After the notebook has saved the model:
```bash
streamlit run app/app.py
```
Enter a home's attributes to get a predicted price and a calibrated 90% range.

## Method summary
- **Preprocessing:** target-missing rows dropped, median imputation for skewed
  numeric fields, percentile-based outlier trimming, `log1p` price transform.
- **Location engineering (contribution 1):** smoothed target encoding of zip/city,
  regional price-per-sqft, and k-means neighborhood clusters — all fit on the
  training split only (no leakage).
- **Uncertainty (contribution 2):** LightGBM quantile regression at the 5th/95th
  percentiles yields a 90% interval; evaluated with PICP and MIW.
- **Reproducibility:** a single `RANDOM_STATE` threads through every split, sample,
  and model.

## Reproducibility
All randomness is seeded with `RANDOM_STATE = 42`. Re-running the notebook produces
identical splits, samples, and model results.