import matplotlib.pyplot as plt
import seaborn as sns


import pandas as pd

# Load dataset
df = pd.read_csv("data/heart.csv")

print("First 5 rows:")
print(df.head())

print("\nShape of dataset:")
print(df.shape)

print("\nInformation about dataset:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())


from sklearn.model_selection import train_test_split

# Separate features and target
X = df.drop("HeartDiseaseorAttack", axis=1)
y = df["HeartDiseaseorAttack"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)


# Save processed files
X_train.to_csv("data/heart_X_train.csv", index=False)
X_test.to_csv("data/heart_X_test.csv", index=False)
y_train.to_csv("data/heart_y_train.csv", index=False)
y_test.to_csv("data/heart_y_test.csv", index=False)

print("\nHeart processed files saved successfully!")
plt.figure(figsize=(5,4))
sns.countplot(x="HeartDiseaseorAttack", data=df)
plt.title("Heart Disease Target Distribution")
plt.show()
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap - Heart Disease")
plt.show()
