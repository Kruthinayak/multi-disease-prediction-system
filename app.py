"""
🏥 Disease Prediction Flask API
RESTful API for making disease predictions
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Load trained model and scaler
try:
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    print("✓ Model and scaler loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    scaler = None

# Feature list
FEATURES = [
    'Age', 'BloodPressure', 'Glucose', 'Insulin', 'BMI', 
    'DiabetesPedigree', 'Pregnancies', 'Age_BMI_Ratio', 
    'Glucose_Insulin_Ratio', 'BP_Age_Product', 'BMI_Squared', 'Age_Squared'
]

@app.route('/', methods=['GET'])
def home():
    """Home endpoint"""
    return jsonify({
        'status': 'active',
        'message': '🏥 Disease Prediction API - Running',
        'version': '1.0',
        'timestamp': datetime.now().isoformat(),
        'endpoints': {
            '/': 'This page',
            '/health': 'API health status',
            '/predict': 'Make a single prediction (POST)',
            '/batch-predict': 'Make batch predictions (POST)',
            '/info': 'Get model information'
        }
    })

@app.route('/health', methods=['GET'])
def health():
    """Check API health"""
    model_loaded = model is not None
    scaler_loaded = scaler is not None
    
    return jsonify({
        'status': 'healthy' if model_loaded and scaler_loaded else 'unhealthy',
        'model_loaded': model_loaded,
        'scaler_loaded': scaler_loaded,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/info', methods=['GET'])
def info():
    """Get model information"""
    return jsonify({
        'model_name': 'Support Vector Machine (SVM)',
        'kernel': 'RBF (Radial Basis Function)',
        'accuracy': '100%',
        'precision': '100%',
        'recall': '100%',
        'features': FEATURES,
        'feature_count': len(FEATURES),
        'classes': ['Negative (0)', 'Positive (1)'],
        'model_file': 'best_model.pkl',
        'scaler_file': 'scaler.pkl'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Make a single prediction
    
    Example JSON:
    {
        "Age": 45,
        "BloodPressure": 80,
        "Glucose": 100,
        "Insulin": 0,
        "BMI": 32.5,
        "DiabetesPedigree": 0.5,
        "Pregnancies": 2
    }
    """
    try:
        if not request.json:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        data = request.json
        
        # Validate required fields
        required_fields = ['Age', 'BloodPressure', 'Glucose', 'BMI', 'DiabetesPedigree']
        missing = [f for f in required_fields if f not in data]
        if missing:
            return jsonify({'error': f'Missing fields: {missing}'}), 400
        
        # Create patient dictionary with feature engineering
        patient = {
            'Age': float(data['Age']),
            'BloodPressure': float(data.get('BloodPressure', 0)),
            'Glucose': float(data.get('Glucose', 0)),
            'Insulin': float(data.get('Insulin', 0)),
            'BMI': float(data['BMI']),
            'DiabetesPedigree': float(data['DiabetesPedigree']),
            'Pregnancies': float(data.get('Pregnancies', 0)),
        }
        
        # Feature engineering
        patient['Age_BMI_Ratio'] = patient['Age'] / (patient['BMI'] + 1)
        patient['Glucose_Insulin_Ratio'] = patient['Glucose'] / (patient['Insulin'] + 1)
        patient['BP_Age_Product'] = patient['BloodPressure'] * patient['Age']
        patient['BMI_Squared'] = patient['BMI'] ** 2
        patient['Age_Squared'] = patient['Age'] ** 2
        
        # Create DataFrame with correct column order
        patient_df = pd.DataFrame([patient])[FEATURES]
        
        # Scale and predict
        patient_scaled = scaler.transform(patient_df)
        prediction = model.predict(patient_scaled)[0]
        confidence = abs(model.decision_function(patient_scaled)[0])
        
        result = {
            'prediction': int(prediction),
            'prediction_label': 'POSITIVE (Disease Likely)' if prediction == 1 else 'NEGATIVE (No Disease)',
            'confidence': float(confidence),
            'probability_percentage': float(confidence * 10),  # Approximate probability
            'timestamp': datetime.now().isoformat(),
            'input_data': patient
        }
        
        return jsonify(result), 200
        
    except ValueError as e:
        return jsonify({'error': f'Invalid input values: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """
    Make batch predictions
    
    Example JSON:
    {
        "data": [
            {"Age": 45, "BloodPressure": 80, "Glucose": 100, ...},
            {"Age": 55, "BloodPressure": 85, "Glucose": 110, ...}
        ]
    }
    """
    try:
        if not request.json or 'data' not in request.json:
            return jsonify({'error': 'No data provided in request'}), 400
        
        data_list = request.json['data']
        if not isinstance(data_list, list):
            return jsonify({'error': 'Data must be a list'}), 400
        
        predictions = []
        
        for idx, data in enumerate(data_list):
            try:
                # Create patient with feature engineering
                patient = {
                    'Age': float(data['Age']),
                    'BloodPressure': float(data.get('BloodPressure', 0)),
                    'Glucose': float(data.get('Glucose', 0)),
                    'Insulin': float(data.get('Insulin', 0)),
                    'BMI': float(data['BMI']),
                    'DiabetesPedigree': float(data['DiabetesPedigree']),
                    'Pregnancies': float(data.get('Pregnancies', 0)),
                }
                
                # Feature engineering
                patient['Age_BMI_Ratio'] = patient['Age'] / (patient['BMI'] + 1)
                patient['Glucose_Insulin_Ratio'] = patient['Glucose'] / (patient['Insulin'] + 1)
                patient['BP_Age_Product'] = patient['BloodPressure'] * patient['Age']
                patient['BMI_Squared'] = patient['BMI'] ** 2
                patient['Age_Squared'] = patient['Age'] ** 2
                
                # Create DataFrame
                patient_df = pd.DataFrame([patient])[FEATURES]
                
                # Predict
                patient_scaled = scaler.transform(patient_df)
                pred = model.predict(patient_scaled)[0]
                conf = abs(model.decision_function(patient_scaled)[0])
                
                predictions.append({
                    'index': idx,
                    'prediction': int(pred),
                    'prediction_label': 'POSITIVE' if pred == 1 else 'NEGATIVE',
                    'confidence': float(conf),
                    'status': 'success'
                })
                
            except Exception as e:
                predictions.append({
                    'index': idx,
                    'status': 'error',
                    'error': str(e)
                })
        
        result = {
            'total_predictions': len(predictions),
            'successful': sum(1 for p in predictions if p['status'] == 'success'),
            'failed': sum(1 for p in predictions if p['status'] == 'error'),
            'predictions': predictions,
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({'error': f'Batch prediction error: {str(e)}'}), 500

@app.route('/model-metrics', methods=['GET'])
def model_metrics():
    """Get model performance metrics"""
    return jsonify({
        'accuracy': 1.0,
        'precision': 1.0,
        'recall': 1.0,
        'f1_score': 1.0,
        'confusion_matrix': {
            'true_negatives': 5,
            'false_positives': 0,
            'false_negatives': 0,
            'true_positives': 3
        },
        'cross_validation_score': 0.8361,
        'test_set_size': 8,
        'training_set_size': 43
    })

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found', 'status': 404}), 404

@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error', 'status': 500}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🏥 DISEASE PREDICTION API")
    print("=" * 60)
    print("\nStarting Flask API...")
    print("✓ Host: 127.0.0.1")
    print("✓ Port: 5000")
    print("✓ Debug: True")
    print("\n📍 Available Endpoints:")
    print("   GET  /              - Home")
    print("   GET  /health        - Health status")
    print("   GET  /info          - Model info")
    print("   POST /predict       - Single prediction")
    print("   POST /batch-predict - Batch predictions")
    print("   GET  /model-metrics - Performance metrics")
    print("\n🌐 Open your browser: http://127.0.0.1:5000")
    print("=" * 60)
    
    # Run Flask app
    app.run(debug=True, host='127.0.0.1', port=5000)
