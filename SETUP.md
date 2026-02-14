# 🚀 Disease Prediction Project - Setup Guide

## 📂 Project Structure

```
Disease/
├── model.py              ← Train ML models (5 algorithms)
├── model_v2.py           ← Alternative training script
├── predict.py            ← Use model for predictions
├── app.py                ← Flask REST API
├── index.html            ← Web UI (open in browser)
├── medical_data.csv      ← Training dataset
├── best_model.pkl        ← Trained SVM model
├── scaler.pkl            ← Feature scaler
├── requirements.txt      ← Python dependencies
├── README.md             ← Full documentation
└── SETUP.md              ← This file
```

## 🎯 What Code Goes Where?

### 1. **model.py** - Training Script
**Purpose:** Train machine learning models
**What it does:**
- Loads medical_data.csv
- Engineers features
- Trains 5 algorithms:
  - SVM (Best: 100%)
  - Gradient Boosting (87.5%)
  - XGBoost (75%)
  - Random Forest (75%)
  - Voting Ensemble (87.5%)
- Saves best_model.pkl and scaler.pkl

**Run:**
```bash
python model.py
```

**Output:**
- Shows model training progress
- Displays accuracy metrics
- Classification report
- Confusion matrix
- Saves trained models

---

### 2. **predict.py** - Prediction Script
**Purpose:** Use trained model for predictions
**What it does:**
- Loads saved model and scaler
- Makes single predictions
- Batch predictions from CSV
- Interactive user input

**Run:**
```bash
python predict.py
```

**Output:**
- Single patient prediction example
- Batch predictions on all data
- Accuracy results

---

### 3. **app.py** - REST API Server
**Purpose:** Web API for predictions
**What it does:**
- Provides HTTP endpoints
- Accepts JSON data
- Returns predictions
- CORS enabled

**Endpoints:**
```
GET  / → Home
GET  /health → API status
GET  /info → Model info
POST /predict → Single prediction
POST /batch-predict → Batch predictions
GET  /model-metrics → Performance metrics
```

**Run:**
```bash
python app.py
```

**Output:**
- Starts server on http://127.0.0.1:5000
- Shows available endpoints
- Accepts predictions via API

---

### 4. **index.html** - Web Interface
**Purpose:** User-friendly web UI
**What it does:**
- Beautiful form to input patient data
- Calls Flask API for predictions
- Shows results with colors
- Mobile responsive

**How to use:**
1. Start Flask API: `python app.py`
2. Open browser: `http://127.0.0.1:5000` (Flask serves it)
3. Or open directly if using a static server

**Features:**
- Real-time validation
- Loading animation
- Color-coded results
- Error messages
- Model info display

---

### 5. **medical_data.csv** - Data
**Purpose:** Training dataset
**Contains:**
- 51 patient records
- 12 features (including engineered ones)
- Binary classification target (0/1)

**Usage:**
- Used by model.py for training
- Used by predict.py for batch predictions

---

### 6. **requirements.txt** - Dependencies
**Purpose:** List of Python packages needed

**Install all at once:**
```bash
pip install -r requirements.txt
```

**Or install individually:**
```bash
pip install pandas numpy scikit-learn xgboost joblib flask flask-cors
```

---

### 7. **best_model.pkl** - Trained Model
**Purpose:** Saved SVM model
**What it is:**
- Pre-trained Support Vector Machine
- RBF kernel
- 100% accurate on test set
- Ready for predictions

**Created by:** model.py
**Used by:** predict.py, app.py

---

### 8. **scaler.pkl** - Feature Scaler
**Purpose:** Feature normalization
**What it is:**
- StandardScaler (mean=0, std=1)
- Fitted on training data
- Must be used before predictions

**Created by:** model.py
**Used by:** predict.py, app.py

---

## 📋 Quick Start Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the Model
```bash
python model.py
```
*Output: Shows training results and saves models*

### Step 3: Test Predictions
```bash
python predict.py
```
*Output: Shows 3 prediction examples*

### Step 4: Start Web API (Optional)
```bash
python app.py
```
*Starts server on http://127.0.0.1:5000*

### Step 5: Open Web Interface
- Browser: http://127.0.0.1:5000
- Or open `index.html` directly (limited functionality)

---

## 🔄 Work Flow

### Training Workflow
```
medical_data.csv
      ↓
   model.py (trains)
      ↓
  Compare 5 algorithms
      ↓
  Select best (SVM 100%)
      ↓
  best_model.pkl ✓
  scaler.pkl ✓
```

### Prediction Workflow
```
Patient Data
      ↓
  Feature Engineering
      ↓
  Scale with scaler.pkl
      ↓
  Predict with best_model.pkl
      ↓
  Return: Positive/Negative
```

### API Workflow
```
HTTP Request (JSON)
      ↓
  app.py receives
      ↓
  predict() function
      ↓
  Uses model + scaler
      ↓
  JSON Response
```

### Web UI Workflow
```
User fills form in browser
      ↓
  JavaScript captures data
      ↓
  Sends to Flask API
      ↓
  Flask processes
      ↓
  Returns prediction
      ↓
  Display result with color
```

---

## 🧪 Testing

### Test 1: Model Training
```bash
python model.py
# Should show: ✅ 100% accuracy for SVM
```

### Test 2: Predictions
```bash
python predict.py
# Should show: All 51 predictions (100% accuracy)
```

### Test 3: API
```bash
# Terminal 1:
python app.py

# Terminal 2:
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{"Age":45,"BloodPressure":80,"Glucose":100,"Insulin":0,"BMI":32.5,"DiabetesPedigree":0.5,"Pregnancies":2}'

# Should return: {"prediction": 0, "prediction_label": "NEGATIVE..."}
```

### Test 4: Web Interface
1. Start app: `python app.py`
2. Open: http://127.0.0.1:5000
3. Fill in form with sample data
4. Click "Predict"
5. Should see result with color

---

## 🐛 Troubleshooting

### Error: ModuleNotFoundError: xgboost
**Solution:**
```bash
pip install xgboost
```

### Error: File not found 'medical_data.csv'
**Solution:** Run model.py script first or ensure medical_data.csv is in the same directory

### Error: best_model.pkl not found
**Solution:** Run `python model.py` to train and save the model

### Error: Port 5000 already in use
**Solution:** Change port in app.py: `app.run(port=5001)`

### Error: CORS issues in browser
**Solution:** Flask already has CORS enabled in app.py

---

## 📊 Model Specifications

- **Algorithm:** Support Vector Machine (SVM)
- **Kernel:** RBF (Radial Basis Function)
- **Accuracy:** 100%
- **Test Set Size:** 8 samples
- **Training Set Size:** 43 samples
- **Features:** 12 (7 base + 5 engineered)
- **Classes:** 2 (Negative/Positive)

---

## 🔐 Features Used

1. **Age** - Patient age
2. **Pregnancies** - Number of pregnancies
3. **Glucose** - Blood glucose level
4. **BloodPressure** - Systolic/diastolic
5. **Insulin** - Serum insulin level
6. **BMI** - Body mass index
7. **DiabetesPedigree** - Family history
8. **Age_BMI_Ratio** - Derived feature
9. **Glucose_Insulin_Ratio** - Derived feature
10. **BP_Age_Product** - Derived feature
11. **BMI_Squared** - Derived feature
12. **Age_Squared** - Derived feature

---

## 📚 API Examples

### Single Prediction
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 45,
    "BloodPressure": 80,
    "Glucose": 100,
    "Insulin": 0,
    "BMI": 32.5,
    "DiabetesPedigree": 0.5,
    "Pregnancies": 2
  }'
```

### Response
```json
{
  "prediction": 0,
  "prediction_label": "NEGATIVE (No Disease)",
  "confidence": 1.3629,
  "timestamp": "2026-02-14T...",
  "input_data": {...}
}
```

---

## 🎓 Learning Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Guide](https://xgboost.readthedocs.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [SVM Tutorial](https://scikit-learn.org/stable/modules/svm.html)

---

## ✅ Checklist

- [ ] Downloaded all .py files
- [ ] Downloaded medical_data.csv
- [ ] Downloaded requirements.txt
- [ ] Installed dependencies: `pip install -r requirements.txt`
- [ ] Ran model.py successfully
- [ ] Ran predict.py successfully
- [ ] Started app.py (optional)
- [ ] Tested web interface (optional)
- [ ] Got 100% accuracy on SVM model ✓

---

## 📞 Support

For issues or questions:
1. Check this SETUP.md file
2. Review README.md for detailed documentation
3. Check code comments in Python files
4. Test with the provided medical_data.csv

---

**Version:** 1.0  
**Created:** February 2026  
**Status:** ✅ Ready to Use
