# =============================================================================
# HOUSE PRICE PREDICTION - END TO END ML PIPELINE
# =============================================================================
# This file covers:
#   1. Data Loading
#   2. Data Cleaning
#   3. Feature Engineering
#   4. Preprocessing (encoding + scaling)
#   5. Train 4 models and compare
#   6. Save best model as .pkl
# Libraries: pandas, numpy, matplotlib, scikit-learn, xgboost
# =============================================================================

import os
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION - change paths here if needed
# =============================================================================
DATA_PATH   = "house_price_raw_dataset.csv"
OUTPUT_DIR  = "outputs"
MODEL_PATH  = os.path.join(OUTPUT_DIR, "best_house_price_model.pkl")
PLOT_PATH   = os.path.join(OUTPUT_DIR, "model_comparison.png")
SAMPLE_SIZE = 200_000   # use a sample for faster training; set None for full data

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================
print("=" * 60)
print("STEP 1: LOADING DATA")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"Raw data shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Use a random sample to keep training fast (reproducible)
if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
    df = df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
    print(f"Using sample of {SAMPLE_SIZE} rows for training.")

print(f"\nWorking data shape: {df.shape}")

# =============================================================================
# STEP 2: DATA CLEANING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2: DATA CLEANING")
print("=" * 60)

# --- 2a. Remove completely duplicate rows ---
before = len(df)
df.drop_duplicates(inplace=True)
print(f"Dropped {before - len(df)} duplicate rows.")

# --- 2b. Fix negative / impossible values ---
# area_sqft must be positive and realistic
df = df[df["area_sqft"] > 0]
df = df[df["area_sqft"] < 50_000]           # outlier cap: 50k sqft is unrealistic for a house

# bhk must be at least 1
df = df[df["bhk"] >= 1]

# bathrooms must be positive
df = df[df["bathrooms"] >= 1]

# property_age cannot be negative (future construction is noise)
df.loc[df["property_age"] < 0, "property_age"] = np.nan

# price must be positive
df = df[df["price"] > 0]

print(f"After removing bad values: {df.shape}")

# --- 2c. Standardize messy categorical values ---

# City: fix spelling / casing issues
city_map = {
    "Luknow":   "Lucknow",
    "Mambai":   "Mumbai",
    " Mumbai":  "Mumbai",
    "mumbai":   "Mumbai",
    "Calcutta": "Kolkata",
}
df["city"] = df["city"].str.strip().replace(city_map)

# Property type: drop placeholder '--' rows
df = df[df["property_type"].notna()]
df = df[df["property_type"].str.strip() != "--"]

# Furnishing: normalize to 3 clean categories
def clean_furnishing(val):
    if pd.isna(val):
        return "Unknown"
    v = str(val).strip().lower()
    if v in ("furnished", "furnish", "furnishd"):
        return "Furnished"
    elif v in ("semi-furnished", "semi furnished", "semi_furnished"):
        return "Semi-Furnished"
    elif v in ("unfurnished", "unfinished"):
        return "Unfurnished"
    return "Unknown"

df["furnishing"] = df["furnishing"].apply(clean_furnishing)

print(f"After cleaning categoricals: {df.shape}")

# =============================================================================
# STEP 3: FEATURE ENGINEERING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3: FEATURE ENGINEERING")
print("=" * 60)

# --- 3a. Count amenities from pipe-separated string ---
# Example: "pool|gym|parking" -> 3
df["amenity_count"] = (
    df["amenities"]
    .fillna("")
    .apply(lambda x: len([a for a in x.split("|") if a.strip()]))
)

# --- 3b. Price per sqft (useful ratio feature) ---
df["price_per_sqft"] = df["price"] / df["area_sqft"]

# --- 3c. Bath-to-BHK ratio ---
df["bath_bhk_ratio"] = df["bathrooms"] / df["bhk"]

# --- 3d. Log-transform target to reduce skew ---
df["log_price"] = np.log1p(df["price"])

print(f"New features added: amenity_count, price_per_sqft, bath_bhk_ratio, log_price")

# =============================================================================
# STEP 4: PREPROCESSING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4: PREPROCESSING")
print("=" * 60)

# --- 4a. Select final features ---
# Drop raw target, amenities text, locality (too many unique values), price_per_sqft (uses target)
FEATURE_COLS = [
    "area_sqft", "bhk", "bathrooms", "floors",
    "property_age", "city", "property_type", "furnishing",
    "amenity_count", "bath_bhk_ratio"
]
TARGET_COL = "log_price"   # we train on log price -> convert back after prediction

df_model = df[FEATURE_COLS + [TARGET_COL]].copy()

# --- 4b. Identify column types before filling ---
num_cols = df_model.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df_model.select_dtypes(include=["object"]).columns.tolist()

# Fill numeric nulls with median (computed on whole set before split is fine for medians)
for col in num_cols:
    median_val = df_model[col].median()
    df_model[col] = df_model[col].fillna(median_val)

# Fill categorical nulls with mode
for col in cat_cols:
    mode_val = df_model[col].mode()[0]
    df_model[col] = df_model[col].fillna(mode_val)

print(f"Nulls after filling: {df_model.isnull().sum().sum()}")

# --- 4c. Label Encode all categorical columns ---
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))
    label_encoders[col] = le

print(f"Encoded columns: {cat_cols}")

# --- 4d. Train/Test split ---
X = df_model.drop(columns=[TARGET_COL])
y = df_model[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

# --- 4e. Feature Scaling (needed for Linear Regression) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# =============================================================================
# STEP 5: TRAIN 4 MODELS AND COMPARE
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5: TRAINING 4 MODELS")
print("=" * 60)

# Helper to evaluate any model
def evaluate_model(name, model, X_tr, X_te, y_tr, y_te, use_scaled=False):
    _X_tr = X_tr if not use_scaled else X_train_scaled
    _X_te = X_te if not use_scaled else X_test_scaled

    model.fit(_X_tr, y_tr)
    y_pred_log = model.predict(_X_te)

    # Convert log predictions back to actual price
    y_pred_actual = np.expm1(y_pred_log)
    y_test_actual = np.expm1(y_te)

    mae  = mean_absolute_error(y_test_actual, y_pred_actual)
    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
    r2   = r2_score(y_test_actual, y_pred_actual)

    print(f"\n{name}")
    print(f"  MAE  : {mae:,.0f}")
    print(f"  RMSE : {rmse:,.0f}")
    print(f"  R2   : {r2:.4f}")

    return {"name": name, "model": model, "mae": mae, "rmse": rmse, "r2": r2}


# MODEL 1: Linear Regression (baseline, needs scaling)
from sklearn.linear_model import LinearRegression
results = []
results.append(evaluate_model(
    "Linear Regression",
    LinearRegression(),
    X_train, X_test, y_train, y_test,
    use_scaled=True
))

# MODEL 2: Random Forest (tree-based, no scaling needed)
from sklearn.ensemble import RandomForestRegressor
results.append(evaluate_model(
    "Random Forest",
    RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42),
    X_train, X_test, y_train, y_test
))

# MODEL 3: Gradient Boosting (sklearn)
from sklearn.ensemble import GradientBoostingRegressor
results.append(evaluate_model(
    "Gradient Boosting",
    GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42),
    X_train, X_test, y_train, y_test
))

# MODEL 4: XGBoost (best for tabular data, fast)
try:
    from xgboost import XGBRegressor
    results.append(evaluate_model(
        "XGBoost",
        XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            verbosity=0
        ),
        X_train, X_test, y_train, y_test
    ))
except ImportError:
    print("\nXGBoost not installed. Skipping. Install with: pip install xgboost")

# =============================================================================
# STEP 6: SELECT BEST MODEL
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6: BEST MODEL SELECTION")
print("=" * 60)

# Best model = highest R2 score
best = max(results, key=lambda x: x["r2"])
print(f"\nBest Model  : {best['name']}")
print(f"Best R2     : {best['r2']:.4f}")
print(f"Best MAE    : {best['mae']:,.0f}")
print(f"Best RMSE   : {best['rmse']:,.0f}")

# =============================================================================
# STEP 7: PLOT - MODEL COMPARISON
# =============================================================================
print("\n" + "=" * 60)
print("STEP 7: SAVING COMPARISON PLOT")
print("=" * 60)

names = [r["name"] for r in results]
r2_scores = [r["r2"] for r in results]
mae_scores = [r["mae"] for r in results]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Model Comparison - House Price Prediction", fontsize=14, fontweight="bold")

# R2 bar chart (higher is better)
bars = axes[0].bar(names, r2_scores, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
axes[0].set_title("R2 Score (Higher is Better)")
axes[0].set_ylabel("R2")
axes[0].set_ylim(0, 1)
for bar, val in zip(bars, r2_scores):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9)
axes[0].tick_params(axis="x", rotation=15)

# MAE bar chart (lower is better)
bars2 = axes[1].bar(names, mae_scores, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
axes[1].set_title("MAE (Lower is Better)")
axes[1].set_ylabel("MAE (INR)")
for bar, val in zip(bars2, mae_scores):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5000,
                 f"{val:,.0f}", ha="center", va="bottom", fontsize=8)
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
print(f"Plot saved: {PLOT_PATH}")
plt.close()

# =============================================================================
# STEP 8: SAVE BEST MODEL + METADATA AS PKL
# =============================================================================
print("\n" + "=" * 60)
print("STEP 8: SAVING BEST MODEL TO PKL")
print("=" * 60)

# Save model + all preprocessing objects together
# so that you can load and predict on new data without re-running the pipeline
model_bundle = {
    "model":          best["model"],
    "model_name":     best["name"],
    "scaler":         scaler,          # StandardScaler (needed for Linear Regression)
    "label_encoders": label_encoders,  # LabelEncoders for city, property_type, furnishing
    "feature_cols":   list(X_train.columns),
    "metrics": {
        "r2":   best["r2"],
        "mae":  best["mae"],
        "rmse": best["rmse"],
    }
}

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model_bundle, f)

print(f"Best model saved: {MODEL_PATH}")
print(f"Model name      : {best['name']}")

# =============================================================================
# STEP 9: HOW TO USE SAVED MODEL (EXAMPLE)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 9: EXAMPLE - LOADING AND PREDICTING WITH SAVED MODEL")
print("=" * 60)

# Load model bundle
with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

loaded_model    = bundle["model"]
loaded_encoders = bundle["label_encoders"]
loaded_scaler   = bundle["scaler"]
feature_cols    = bundle["feature_cols"]

# New sample data for prediction
new_house = pd.DataFrame([{
    "area_sqft":      1200,
    "bhk":            3,
    "bathrooms":      2,
    "floors":         2.0,
    "property_age":   5.0,
    "city":           "Mumbai",
    "property_type":  "Apartment",
    "furnishing":     "Furnished",
    "amenity_count":  4,
    "bath_bhk_ratio": 2 / 3,
}])

# Apply same label encoding as training
for col, le in loaded_encoders.items():
    if col in new_house.columns:
        # Handle unseen labels safely
        new_house[col] = new_house[col].apply(
            lambda x: x if x in le.classes_ else le.classes_[0]
        )
        new_house[col] = le.transform(new_house[col].astype(str))

# Ensure column order matches training
new_house = new_house[feature_cols]

# Predict (model is XGBoost/RF so no scaling needed; scaler is in bundle for LR)
log_pred     = loaded_model.predict(new_house)
price_pred   = np.expm1(log_pred)[0]

print(f"\nPredicted Price for sample house: INR {price_pred:,.0f}")
print(f"\nModel used: {bundle['model_name']}")
print(f"Training R2: {bundle['metrics']['r2']:.4f}")
print(f"Training MAE: {bundle['metrics']['mae']:,.0f}")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
print(f"Outputs saved in: {OUTPUT_DIR}/")
print(f"  - {MODEL_PATH}")
print(f"  - {PLOT_PATH}")