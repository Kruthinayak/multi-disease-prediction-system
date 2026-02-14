from flask import Flask, render_template, request, redirect, url_for, session
import pickle
import numpy as np
import json
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'healthai_secret_key_2024'

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Load/Save data functions
def load_data():
    try:
        with open('data.json', 'r') as f:
            return json.load(f)
    except:
        return {"predictions": [], "stats": {"total": 0, "healthy": 0, "at_risk": 0}}

def save_data(data):
    with open('data.json', 'w') as f:
        json.dump(data, f, indent=2)


# ---------------- LOGIN PAGE ----------------
@app.route("/")
def login():
    return render_template("login.html")

@app.route("/login", methods=["POST"])
def do_login():
    session['logged_in'] = True
    return redirect(url_for('dashboard'))

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for('login'))


# ---------------- DASHBOARD PAGE ----------------
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    data = load_data()
    stats = data['stats']
    predictions = data['predictions']
    
    # Calculate accuracy (mock for now)
    accuracy = 98.5 if stats['total'] > 0 else 0
    
    return render_template("dashboard.html", 
                         total=stats['total'],
                         healthy=stats['healthy'],
                         at_risk=stats['at_risk'],
                         accuracy=accuracy,
                         predictions=predictions)


# ---------------- PREDICTION PAGE ----------------
@app.route("/predict-page")
def predict_page():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template("index.html")


# ---------------- PREDICTION ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    try:
        age = float(request.form["age"])
        glucose = float(request.form["glucose"])
        bp = float(request.form["bp"])
        bmi = float(request.form["bmi"])

        features = np.array([[age, glucose, bp, bmi]])
        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)[0]

        # Load existing data
        data = load_data()
        
        # Save prediction
        prediction_record = {
            "age": age,
            "glucose": glucose,
            "bp": bp,
            "bmi": bmi,
            "result": int(prediction),
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        data['predictions'].append(prediction_record)
        
        # Update stats
        data['stats']['total'] += 1
        if prediction == 1:
            data['stats']['at_risk'] += 1
            result = "⚠️ High Risk of Disease Detected"
        else:
            data['stats']['healthy'] += 1
            result = "✅ No Disease Risk"
        
        save_data(data)

        return render_template("index.html", prediction=result)

    except:
        return render_template("index.html", prediction="Error in input data")


# ---------------- OTHER PAGES ----------------
@app.route("/analytics")
def analytics():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    data = load_data()
    return render_template("analytics.html", predictions=data['predictions'])

@app.route("/patients")
def patients():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    data = load_data()
    return render_template("patients.html", predictions=data['predictions'])

@app.route("/reports")
def reports():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    data = load_data()
    return render_template("reports.html", stats=data['stats'])

@app.route("/settings")
def settings():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template("settings.html")


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)
