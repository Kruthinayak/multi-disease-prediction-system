# 🚀 QUICK START GUIDE

## ⚠️ **IMPORTANT: Virtual Environment Required**

Your project uses a **Virtual Environment (venv)** which contains all Python packages.

When you run `python app.py` from PowerShell, it uses **system Python** (which doesn't have Flask).

---

## ✅ **SOLUTION: Use the Batch Files**

I created 3 batch files for you that will automatically activate venv:

### **1️⃣ Run Flask API** (Web Server)
**Double-click this file:**
```
run_api.bat
```
Then open browser: **http://127.0.0.1:5000**

### **2️⃣ Train the Model**
**Double-click this file:**
```
run_training.bat
```
Shows training results and 100% accuracy

### **3️⃣ Make Predictions**
**Double-click this file:**
```
run_predict.bat
```
Shows prediction examples

---

## 🖥️ **Alternative: PowerShell Commands**

If you prefer using PowerShell terminal:

### **Step 1: Activate Virtual Environment (once per session)**
```powershell
.\venv\Scripts\activate
```
You'll see `(venv)` in your prompt.

### **Step 2: Run Any Script**
```powershell
python app.py          # Start Flask API
python predict.py      # Make predictions
python model_simple.py # Train model
```

---

## 📁 **What's What**

| File | Action | Purpose |
|------|--------|---------|
| **run_api.bat** | Double-click | Start Flask API server |
| **run_training.bat** | Double-click | Train ML model |
| **run_predict.bat** | Double-click | Make predictions |
| app.py | Python script | REST API code |
| predict.py | Python script | Prediction code |
| model_simple.py | Python script | Training code |

---

## 🌐 **Quick Access**

Once API is running:
- **Web UI:** http://127.0.0.1:5000
- **Health Check:** http://127.0.0.1:5000/health
- **Model Info:** http://127.0.0.1:5000/info

---

## ❌ **Why You Got Flask Error**

```
python app.py  ❌ WRONG
└─ Uses system Python (no Flask)

.\venv\Scripts\activate
python app.py  ✅ RIGHT
└─ Uses venv Python (has Flask)
```

---

## 📋 **Checklist**

- ✅ Virtual environment created (venv/)
- ✅ All packages installed in venv
- ✅ Batch files created (run_api.bat, etc.)
- ✅ Model trained (100% accuracy)
- ✅ API ready to use

---

## 🎯 **Start Here**

**Option 1 (Easiest):** Double-click **run_api.bat** → Open browser → http://127.0.0.1:5000

**Option 2 (Terminal):**
```powershell
.\venv\Scripts\activate
python app.py
```
Then open browser: http://127.0.0.1:5000

---

**All set! Your disease prediction system is ready to use!** 🏥
