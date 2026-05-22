"""
Train ML models for AIoT Agriculture System.

Run this ONCE from the project root:
    python train_models.py

Outputs:
    ml_models/irrigation_model.pkl   — Random Forest classifier
    ml_models/label_encoder.pkl      — Crop label encoder
    ml_models/scaler.pkl             — StandardScaler
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ── Setup ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / 'aiot_agriculture_dataset.csv'
MODEL_DIR = BASE_DIR / 'ml_models'
MODEL_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("  AIoT Agriculture — Model Training Script")
print("=" * 60)

# ── 1. Load Dataset ────────────────────────────────────────────────────────
print("\n[1/4] Loading dataset...")
if not CSV_PATH.exists():
    print(f"ERROR: {CSV_PATH} not found! Place the CSV at project root.")
    sys.exit(1)

df = pd.read_csv(CSV_PATH)
print(f"     Loaded {len(df)} records, {df.shape[1]} columns.")
print(f"     Crops: {sorted(df['crop'].unique())}")
print(f"     Irrigation balance: {df['irrigation_needed'].value_counts().to_dict()}")

# ── 2. Prepare Features ────────────────────────────────────────────────────
print("\n[2/4] Preparing features...")

FEATURE_COLS = ['soil_moisture', 'temperature', 'humidity', 'nitrogen',
                'phosphorus', 'potassium', 'ph']
TARGET_COL = 'irrigation_needed'

# Encode crop name as a numeric feature
le_crop = LabelEncoder()
df['crop_encoded'] = le_crop.fit_transform(df['crop'])
FEATURE_COLS_FULL = FEATURE_COLS + ['crop_encoded']

X = df[FEATURE_COLS_FULL].values
y = df[TARGET_COL].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"     Train: {len(X_train)}, Test: {len(X_test)}")

# ── 3. Train Random Forest ─────────────────────────────────────────────────
print("\n[3/4] Training Random Forest Classifier...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cv_scores = cross_val_score(rf_model, X_scaled, y, cv=5)

print(f"     Test Accuracy    : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"     Cross-Val (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print("\n     Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=['No Irrigation', 'Irrigation Needed']))

# Feature importance
importances = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS_FULL)
print("\n     Top Feature Importances:")
print(importances.sort_values(ascending=False).head(5).to_string())

# ── 4. Save Models ─────────────────────────────────────────────────────────
print("\n[4/4] Saving models...")
joblib.dump(rf_model,  MODEL_DIR / 'irrigation_model.pkl')
joblib.dump(scaler,    MODEL_DIR / 'scaler.pkl')
joblib.dump(le_crop,   MODEL_DIR / 'label_encoder.pkl')

print(f"     ✅ irrigation_model.pkl  → {MODEL_DIR}")
print(f"     ✅ scaler.pkl            → {MODEL_DIR}")
print(f"     ✅ label_encoder.pkl     → {MODEL_DIR}")

print("\n" + "=" * 60)
print("  Training complete!")
print("  NOTE: For CNN disease model, run train_cnn.py separately")
print("        after placing plant disease images in dataset/ folder.")
print("=" * 60)
