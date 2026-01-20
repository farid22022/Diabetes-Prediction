# diabetes_rf_train.py
# Trains Random Forest pipeline for Pima Indians Diabetes dataset
# Saves model as diabetes_rf_pipeline.pkl

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

# ───────────────────────────────────────────────
# 1. Load and prepare data
# ───────────────────────────────────────────────
df = pd.read_csv("diabetes.csv")

# Treat 0 as missing in these medical columns
zero_as_missing = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[zero_as_missing] = df[zero_as_missing].replace(0, np.nan)

# ───────────────────────────────────────────────
# 2. Feature Engineering (minimal version for clean pipeline)
# ───────────────────────────────────────────────
# Interaction term
df['glucose_age_interact'] = df['Glucose'] * df['Age']

# BMI category (will be one-hot encoded)
def bmi_category(bmi):
    if pd.isna(bmi): return np.nan
    if bmi < 18.5: return 'underweight'
    elif bmi < 25: return 'normal'
    elif bmi < 30: return 'overweight'
    else: return 'obese'

df['bmi_category'] = df['BMI'].apply(bmi_category)

# ───────────────────────────────────────────────
# 3. Define X and y
# ───────────────────────────────────────────────
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# ───────────────────────────────────────────────
# 4. Column types
# ───────────────────────────────────────────────
numeric_features = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
    'glucose_age_interact'
]

categorical_features = ['bmi_category']

# ───────────────────────────────────────────────
# 5. Preprocessing pipeline
# ───────────────────────────────────────────────
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, numeric_features),
    ('cat', cat_transformer, categorical_features)
])

# ───────────────────────────────────────────────
# 6. Final model pipeline
# ───────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=6,
    min_samples_split=4,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', model)
])

# ───────────────────────────────────────────────
# 7. Train / Test split + Fit
# ───────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)

# ───────────────────────────────────────────────
# 8. Quick evaluation
# ───────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("Test Accuracy : {:.3f}".format(accuracy_score(y_test, y_pred)))
print("Test F1       : {:.3f}".format(f1_score(y_test, y_pred)))
print("Test ROC-AUC  : {:.3f}".format(roc_auc_score(y_test, y_prob)))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ───────────────────────────────────────────────
# 9. Save the full pipeline
# ───────────────────────────────────────────────
with open("diabetes_rf_pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("\nModel saved as: diabetes_rf_pipeline.pkl")