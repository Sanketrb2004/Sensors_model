# predict.py

import joblib

# STEP 1: Load trained model
model = joblib.load("water_model.pkl")

# STEP 2: Label mapping
labels = {
    2: "Good",
    1: "Moderate",
    0: "Bad"
}


# STEP 3: Take user input
print("\nEnter CURRENT sensor values:\n")

pH = float(input("Enter pH: "))
DO = float(input("Enter DO (mg/L): "))
temp = float(input("Enter Temperature (°C): "))
turb = float(input("Enter Turbidity (NTU): "))
hour = int(input("Enter Hour (0-23): "))
day = int(input("Enter Day (1-31): "))
month = int(input("Enter Month (1-12): "))


# STEP 4: Prepare input (same order as training)
sample = [[pH, DO, temp, turb, hour, day, month]]


# STEP 5: Predict CURRENT condition
prediction = model.predict(sample)[0]


# STEP 6: Show result
print("\n💧 Water Quality:", labels[prediction])