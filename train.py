# train.py

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


# STEP 1: Load dataset
df = pd.read_csv("tilapia_water_quality.csv")


# STEP 2: Rename columns
df.rename(columns={
    'temperature_c': 'Temperature',
    'dissolved_oxygen_mg_l': 'DO',
    'ph': 'pH',
    'turbidity_ntu': 'Turbidity'
}, inplace=True)


# STEP 3: Add slight variation (only if data is too uniform)
np.random.seed(42)

df['Temperature'] += np.random.normal(0, 0.6, len(df))
df['DO'] += np.random.normal(0, 0.3, len(df))
df['pH'] += np.random.normal(0, 0.1, len(df))
df['Turbidity'] += np.random.normal(0, 1.0, len(df))


# STEP 4: Improved labeling (balanced + realistic)
def label_water(row):
    if (
        6.5 <= row['pH'] <= 8.5 and
        row['DO'] >= 5 and
        26 <= row['Temperature'] <= 31 and
        row['Turbidity'] < 50
    ):
        return 2   # Good

    elif (
        5.5 <= row['pH'] <= 9.5 and
        row['DO'] >= 3 and
        20 <= row['Temperature'] <= 34
    ):
        return 1   # Moderate

    else:
        return 0   # Bad

df['Label'] = df.apply(label_water, axis=1)


# 🔍 CHECK LABEL DISTRIBUTION (IMPORTANT)
print("\n📊 Label Distribution BEFORE training:\n")
print(df['Label'].value_counts())


# STEP 5: Convert timestamp → time features
df['timestamp'] = pd.to_datetime(df['timestamp'])

df['hour'] = df['timestamp'].dt.hour
df['day'] = df['timestamp'].dt.day
df['month'] = df['timestamp'].dt.month


# STEP 6: Features & target
X = df[['pH', 'DO', 'Temperature', 'Turbidity', 'hour', 'day', 'month']]
y = df['Label']


# STEP 7: Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# STEP 8: Train model (IMPROVED)
model = RandomForestClassifier(
    n_estimators=120,
    max_depth=10,
    random_state=42,
    class_weight='balanced'   # 🔥 VERY IMPORTANT
)

model.fit(X_train, y_train)


# STEP 9: Evaluate
y_pred = model.predict(X_test)

print("\n📊 Model Performance:\n")
print(classification_report(y_test, y_pred))

print("\n🧾 Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# STEP 10: Save model
joblib.dump(model, "water_model.pkl")

print("\n✅ Model saved as water_model.pkl")