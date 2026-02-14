import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd

# Load dataset
df = pd.read_csv("data/diabetes.csv")

# Show first 5 rows
print(df.head())

print("\nShape of dataset:")
print(df.shape)

print("\nInformation about dataset:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

import numpy as np

# Replace 0 with NaN in specific columns
columns_to_fix = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in columns_to_fix:
    df[col] = df[col].replace(0, np.nan)

print("\nMissing values after replacing zeros:")
print(df.isnull().sum())


from sklearn.model_selection import train_test_split

# Separate features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)


# Save processed files
X_train.to_csv("data/diabetes_X_train.csv", index=False)
X_test.to_csv("data/diabetes_X_test.csv", index=False)
y_train.to_csv("data/diabetes_y_train.csv", index=False)
y_test.to_csv("data/diabetes_y_test.csv", index=False)

print("\nDiabetes processed files saved successfully!")
# Target distribution
plt.figure(figsize=(5,4))
sns.countplot(x="Outcome", data=df)
plt.title("Diabetes Target Distribution")
plt.show()
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap - Diabetes")
plt.show()
