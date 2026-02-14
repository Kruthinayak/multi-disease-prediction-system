# Import Libraries
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Load Dataset
data = pd.read_csv("medical_data.csv")

# Feature Engineering
data['Age_BMI_Ratio'] = data['Age'] / (data['BMI'] + 1)
data['Glucose_Insulin_Ratio'] = data['Glucose'] / (data['Insulin'] + 1)
data['BP_Age_Product'] = data['BloodPressure'] * data['Age']
data['BMI_Squared'] = data['BMI'] ** 2
data['Age_Squared'] = data['Age'] ** 2

# Features and Target
X = data.drop("Target", axis=1)
y = data["Target"]

# Train-Test Split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("="*60)
print("🤖 MACHINE LEARNING MODEL TRAINING")
print("="*60)

# SVM Model
print("\n1️⃣  Training SVM (Kernel: RBF)...")
svm_model = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
svm_model.fit(X_train_scaled, y_train)
svm_pred = svm_model.predict(X_test_scaled)
svm_accuracy = accuracy_score(y_test, svm_pred)
svm_cv = cross_val_score(svm_model, X_train_scaled, y_train, cv=5).mean()
print(f"   ✓ Test Accuracy: {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%)")
print(f"   ✓ CV Score:     {svm_cv:.4f}")

# Gradient Boosting Model
print("\n2️⃣  Training Gradient Boosting...")
gb_model = GradientBoostingClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8, random_state=42)
gb_model.fit(X_train_scaled, y_train)
gb_pred = gb_model.predict(X_test_scaled)
gb_accuracy = accuracy_score(y_test, gb_pred)
gb_cv = cross_val_score(gb_model, X_train_scaled, y_train, cv=5).mean()
print(f"   ✓ Test Accuracy: {gb_accuracy:.4f} ({gb_accuracy*100:.2f}%)")
print(f"   ✓ CV Score:     {gb_cv:.4f}")

# XGBoost Model
print("\n3️⃣  Training XGBoost...")
xgb_model = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
xgb_model.fit(X_train_scaled, y_train)
xgb_pred = xgb_model.predict(X_test_scaled)
xgb_accuracy = accuracy_score(y_test, xgb_pred)
xgb_cv = cross_val_score(xgb_model, X_train_scaled, y_train, cv=5).mean()
print(f"   ✓ Test Accuracy: {xgb_accuracy:.4f} ({xgb_accuracy*100:.2f}%)")
print(f"   ✓ CV Score:     {xgb_cv:.4f}")

# Random Forest Model
print("\n4️⃣  Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=2, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_cv = cross_val_score(rf_model, X_train_scaled, y_train, cv=5).mean()
print(f"   ✓ Test Accuracy: {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
print(f"   ✓ CV Score:     {rf_cv:.4f}")

# Voting Ensemble
print("\n5️⃣  Creating Voting Ensemble (SVM + GB + XGB)...")
voting_clf = VotingClassifier(
    estimators=[
        ('svm', svm_model),
        ('gb', gb_model),
        ('xgb', xgb_model),
    ],
    voting='soft'
)
voting_clf.fit(X_train_scaled, y_train)
voting_pred = voting_clf.predict(X_test_scaled)
voting_accuracy = accuracy_score(y_test, voting_pred)
voting_cv = cross_val_score(voting_clf, X_train_scaled, y_train, cv=5).mean()
print(f"   ✓ Test Accuracy: {voting_accuracy:.4f} ({voting_accuracy*100:.2f}%)")
print(f"   ✓ CV Score:     {voting_cv:.4f}")

# Find best model
models_dict = {
    'SVM': (svm_model, svm_accuracy, svm_pred),
    'Gradient Boosting': (gb_model, gb_accuracy, gb_pred),
    'XGBoost': (xgb_model, xgb_accuracy, xgb_pred),
    'Random Forest': (rf_model, rf_accuracy, rf_pred),
    'Voting Ensemble': (voting_clf, voting_accuracy, voting_pred),
}

best_model_name = max(models_dict, key=lambda x: models_dict[x][1])
best_model, best_accuracy, best_predictions = models_dict[best_model_name]

# Results
print("\n" + "="*60)
print(f"🏆 BEST MODEL: {best_model_name}")
print(f"🎯 Final Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
print("="*60)

print("\n📊 Classification Report:")
print(classification_report(y_test, best_predictions, target_names=['Negative', 'Positive']))

print("\n🔍 Confusion Matrix:")
cm = confusion_matrix(y_test, best_predictions)
print(cm)
print(f"\nTrue Negatives:  {cm[0, 0]}")
print(f"False Positives: {cm[0, 1]}")
print(f"False Negatives: {cm[1, 0]}")
print(f"True Positives:  {cm[1, 1]}")

# Accuracy status
print("\n" + "="*60)
if best_accuracy >= 0.95:
    print("✅ TARGET ACHIEVED: 95%+ Accuracy Reached!")
elif best_accuracy >= 0.90:
    print("⚠️  GOOD: 90%+ Accuracy (Near target)")
else:
    print("⏳ MODERATE: Room for improvement")
print("="*60)

# Save Best Model
joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n✓ Model saved successfully!")
