import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. LOAD FLOOD DATASET
# ============================================================

df = pd.read_csv(r"D:\Raj  Aditya Nag\Coding (backup)\Kachodi backend\Jal_drishti_model\flood_risk_dataset_india.csv")


# ============================================================
# 2. BASIC DATA CLEANING
# ============================================================

# Fill missing categorical values
categorical_features = ['Land Cover', 'Soil Type']

for col in categorical_features:
    df[col] = df[col].fillna("Unknown")


# Fill missing numerical values with their median
numerical_features = [
    'Latitude',
    'Longitude',
    'Rainfall (mm)',
    'Temperature (°C)',
    'Humidity (%)',
    'River Discharge (m³/s)',
    'Water Level (m)',
    'Elevation (m)',
    'Population Density',
    'Infrastructure',
    'Historical Floods'
]

for col in numerical_features:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(df[col].median())


# Remove rows where the target is missing
df = df.dropna(subset=['Flood Occurred'])


# Make sure the target is an integer classification label
df['Flood Occurred'] = df['Flood Occurred'].astype(int)


# ============================================================
# 3. SELECT FEATURES AND TARGET
# ============================================================

X = df[
    categorical_features +
    numerical_features
]

y = df['Flood Occurred']


# ============================================================
# 4. PREPROCESSING
# ============================================================

# One-hot encode categorical variables.
# handle_unknown='ignore' allows the model to predict even if
# a new land-cover or soil category appears later.
preprocessor = ColumnTransformer(
    transformers=[
        (
            'cat',
            OneHotEncoder(handle_unknown='ignore'),
            categorical_features
        ),
        (
            'num',
            'passthrough',
            numerical_features
        )
    ]
)


# ============================================================
# 5. RANDOM FOREST CLASSIFICATION MODEL
# ============================================================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)


# ============================================================
# 6. COMPLETE ML PIPELINE
# ============================================================

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', model)
])


# ============================================================
# 7. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================================
# 8. TRAIN MODEL
# ============================================================

pipeline.fit(X_train, y_train)


# ============================================================
# 9. MAKE PREDICTIONS
# ============================================================

pred = pipeline.predict(X_test)
pred_probability = pipeline.predict_proba(X_test)[:, 1]


# ============================================================
# 10. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, pred)
precision = precision_score(y_test, pred, zero_division=0)
recall = recall_score(y_test, pred, zero_division=0)
f1 = f1_score(y_test, pred, zero_division=0)
roc_auc = roc_auc_score(y_test, pred_probability)

print("\n================ FLOOD PREDICTION RESULTS ================\n")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    pred,
    target_names=['No Flood', 'Flood'],
    zero_division=0
))


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

# Get feature names after one-hot encoding
encoded_feature_names = pipeline.named_steps[
    'preprocessor'
].named_transformers_['cat'].get_feature_names_out(
    categorical_features
)

feature_names = np.concatenate([
    encoded_feature_names,
    numerical_features
])

importances = pipeline.named_steps['model'].feature_importances_

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(
    by='Importance',
    ascending=False
)

print("\nTop 15 Most Important Features:")
print(feature_importance.head(15).to_string(index=False))


# ============================================================
# 12. EXAMPLE FLOOD-RISK PREDICTIONS
# ============================================================

# Probability of a flood occurring
risk_probability = pred_probability * 100

results = X_test.copy()
results['Actual Flood'] = y_test.values
results['Predicted Flood'] = pred
results['Flood Probability (%)'] = risk_probability

print("\nSample Predictions:")
print(results.head(10).to_string(index=False))


# ============================================================
# 13. SAVE THE TRAINED MODEL
# ============================================================

joblib.dump(
    pipeline,
    'flood_prediction_model.joblib'
)

print("\nModel saved as: flood_prediction_model.joblib")
