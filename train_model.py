import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# Create Sample Medical Dataset
# -----------------------------

# Columns:
# Age, BloodPressure, Cholesterol, Diabetes
data = {
    "Age": [25, 30, 45, 50, 35, 60, 40, 55, 28, 48, 33, 62],
    "BP": [120, 130, 140, 150, 135, 160, 145, 155, 125, 142, 132, 165],
    "Cholesterol": [200, 210, 240, 260, 220, 280, 230, 270, 205, 250, 215, 290],
    "Diabetes": [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1],
    "Disease": [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1]  # Target
}

df = pd.DataFrame(data)

# -----------------------------
# Split Features and Target
# -----------------------------
X = df[["Age", "BP", "Cholesterol", "Diabetes"]]
y = df["Disease"]

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Scaling
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Train Model
# -----------------------------
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# -----------------------------
# Check Accuracy
# -----------------------------
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("Model trained successfully!")
print("Accuracy:", accuracy)

# -----------------------------
# Save Model and Scaler
# -----------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("model.pkl and scaler.pkl saved successfully!")
