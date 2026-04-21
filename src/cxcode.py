# --------------------------------------------------------
#  AIML PBL PROJECT
#  Title: Lack of Policies Addressing Airborne Pollution
#  Task: Predict AQI using Random Forest Regressor
#  Student: Ankit Nirala (1CSE25)
# --------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# --------------------------------------------------------
# STEP 1: CREATE SYNTHETIC DATASET
# --------------------------------------------------------

np.random.seed(42)

n_samples = 1000

data = {
    "PM2.5": np.random.uniform(10, 300, n_samples),
    "PM10": np.random.uniform(20, 400, n_samples),
    "NO2": np.random.uniform(5, 200, n_samples),
    "SO2": np.random.uniform(2, 100, n_samples),
    "CO": np.random.uniform(0.5, 10, n_samples),
    "O3": np.random.uniform(10, 250, n_samples),
}

df = pd.DataFrame(data)

# Create AQI using a weighted formula (simulated logic)
df["AQI"] = (
    0.4 * df["PM2.5"] +
    0.2 * df["PM10"] +
    0.1 * df["NO2"] +
    0.1 * df["SO2"] +
    0.1 * df["CO"] * 10 +
    0.1 * df["O3"]
)

# Add some noise to make it realistic
df["AQI"] += np.random.normal(0, 10, n_samples)

# --------------------------------------------------------
# STEP 2: DATA CLEANING
# --------------------------------------------------------

df = df.dropna()

pollutants = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
for col in pollutants:
    df = df[df[col] >= 0]

# --------------------------------------------------------
# STEP 3: FEATURE SELECTION
# --------------------------------------------------------

X = df[pollutants]
y = df["AQI"]

# --------------------------------------------------------
# STEP 4: TRAIN-TEST SPLIT
# --------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------------
# STEP 5: MODEL TRAINING
# --------------------------------------------------------

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# --------------------------------------------------------
# STEP 6: PREDICTION
# --------------------------------------------------------

predictions = model.predict(X_test)

# --------------------------------------------------------
# STEP 7: EVALUATION
# --------------------------------------------------------

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Evaluation:")
print("Mean Absolute Error:", round(mae, 2))
print("R² Score:", round(r2, 2))

# --------------------------------------------------------
# STEP 8: AQI CATEGORY FUNCTION
# --------------------------------------------------------

def categorize_aqi(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 200:
        return "Poor"
    elif aqi <= 300:
        return "Very Poor"
    else:
        return "Hazardous"

categories = [categorize_aqi(aqi) for aqi in predictions]

# --------------------------------------------------------
# STEP 9: ALERT SYSTEM
# --------------------------------------------------------

print("\nAlerts:")
for i, aqi in enumerate(predictions[:10]):
    if aqi > 200:
        print(f"⚠️ High Pollution Risk! Predicted AQI = {aqi:.2f}")

# --------------------------------------------------------
# STEP 10: VISUALIZATION
# --------------------------------------------------------

plt.figure(figsize=(10, 5))
plt.plot(y_test.values[:50], label="Actual AQI")
plt.plot(predictions[:50], label="Predicted AQI")
plt.xlabel("Sample Index")
plt.ylabel("AQI")
plt.title("Actual vs Predicted AQI")
plt.legend()
plt.show()
