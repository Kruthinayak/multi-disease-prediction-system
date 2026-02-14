# Disease Prediction Script
import joblib
import pandas as pd
import numpy as np

# Load the trained model and scaler
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

print("=" * 60)
print("🏥 DISEASE PREDICTION SYSTEM")
print("=" * 60)

# Example 1: Single prediction
print("\n📋 Example 1: Single Patient Prediction\n")

# Input patient data
patient_data = {
    'Age': 45,
    'BloodPressure': 80,
    'Glucose': 100,
    'Insulin': 0,
    'BMI': 32.5,
    'DiabetesPedigree': 0.5,
    'Pregnancies': 2,
    'Age_BMI_Ratio': 45 / (32.5 + 1),
    'Glucose_Insulin_Ratio': 100 / (0 + 1),
    'BP_Age_Product': 80 * 45,
    'BMI_Squared': 32.5 ** 2,
    'Age_Squared': 45 ** 2,
}

# Convert to DataFrame
patient_df = pd.DataFrame([patient_data])
print("Patient Data:")
print(patient_df)

# Scale the data
patient_scaled = scaler.transform(patient_df)

# Make prediction
prediction = model.predict(patient_scaled)
probability = model.decision_function(patient_scaled)

print(f"\n✓ Prediction: {'POSITIVE ⚠️ (Disease likely)' if prediction[0] == 1 else 'NEGATIVE ✓ (Disease unlikely)'}")
print(f"✓ Confidence: {abs(probability[0]):.4f}")

# Example 2: Batch predictions from CSV
print("\n" + "=" * 60)
print("📋 Example 2: Batch Predictions from CSV\n")

# Load new data
new_data = pd.read_csv("medical_data.csv")

# Feature Engineering
new_data['Age_BMI_Ratio'] = new_data['Age'] / (new_data['BMI'] + 1)
new_data['Glucose_Insulin_Ratio'] = new_data['Glucose'] / (new_data['Insulin'] + 1)
new_data['BP_Age_Product'] = new_data['BloodPressure'] * new_data['Age']
new_data['BMI_Squared'] = new_data['BMI'] ** 2
new_data['Age_Squared'] = new_data['Age'] ** 2

# Separate features and target
X_new = new_data.drop("Target", axis=1)
y_actual = new_data["Target"]

# Scale and predict
X_new_scaled = scaler.transform(X_new)
predictions = model.predict(X_new_scaled)

# Create results DataFrame
results_df = pd.DataFrame({
    'Age': X_new['Age'].values,
    'BMI': X_new['BMI'].values,
    'Glucose': X_new['Glucose'].values,
    'Predicted': predictions,
    'Actual': y_actual.values,
    'Correct': predictions == y_actual.values
})

print(results_df.head(10))
print(f"\nTotal Predictions: {len(results_df)}")
print(f"Correct: {results_df['Correct'].sum()} ✓")
print(f"Incorrect: {(~results_df['Correct']).sum()} ✗")
print(f"Accuracy: {results_df['Correct'].sum() / len(results_df) * 100:.2f}%")

# Example 3: Interactive prediction
print("\n" + "=" * 60)
print("📋 Example 3: Interactive Prediction\n")

def predict_disease():
    """Get user input and make prediction"""
    print("\nEnter patient information:")
    
    try:
        age = float(input("Age: "))
        pregnancies = float(input("Pregnancies: "))
        glucose = float(input("Glucose (mg/dL): "))
        bp = float(input("Blood Pressure (mmHg): "))
        insulin = float(input("Insulin (µU/mL): "))
        bmi = float(input("BMI (kg/m²): "))
        diabetes_pedigree = float(input("Diabetes Pedigree: "))
        
        # Feature engineering
        patient = {
            'Age': age,
            'BloodPressure': bp,
            'Glucose': glucose,
            'Insulin': insulin,
            'BMI': bmi,
            'DiabetesPedigree': diabetes_pedigree,
            'Pregnancies': pregnancies,
            'Age_BMI_Ratio': age / (bmi + 1),
            'Glucose_Insulin_Ratio': glucose / (insulin + 1),
            'BP_Age_Product': bp * age,
            'BMI_Squared': bmi ** 2,
            'Age_Squared': age ** 2,
        }
        
        # Predict
        patient_df = pd.DataFrame([patient])
        patient_scaled = scaler.transform(patient_df)
        pred = model.predict(patient_scaled)
        
        result = "POSITIVE ⚠️ (Disease Likely)" if pred[0] == 1 else "NEGATIVE ✓ (Disease Unlikely)"
        print(f"\n{'='*40}")
        print(f"Prediction Result: {result}")
        print(f"{'='*40}\n")
        
    except ValueError:
        print("❌ Invalid input! Please enter valid numbers.")

# Uncomment to use interactive prediction
# predict_disease()

print("\n" + "=" * 60)
print("✅ Prediction script completed!")
print("=" * 60)
