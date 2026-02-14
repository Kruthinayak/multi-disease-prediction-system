import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/liver.csv")

print("Initial missing values:")
print(df.isnull().sum())

# Fill missing values correctly
df["alkphos"] = df["alkphos"].fillna(df["alkphos"].mean())

print("\nMissing values after filling:")
print(df.isnull().sum())

# Convert gender to numeric
df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

# Separate features and target
X = df.drop("is_patient", axis=1)
y = df["is_patient"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)



# Save processed files
X_train.to_csv("data/liver_X_train.csv", index=False)
X_test.to_csv("data/liver_X_test.csv", index=False)
y_train.to_csv("data/liver_y_train.csv", index=False)
y_test.to_csv("data/liver_y_test.csv", index=False)

print("\nLiver processed files saved successfully!")
plt.figure(figsize=(5,4))
sns.countplot(x="is_patient", data=df)
plt.title("Liver Disease Target Distribution")
plt.show()
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap - Liver Disease")
plt.show()
