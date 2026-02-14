#!/usr/bin/env python
"""
Auto-starter for Flask API
This script automatically starts the Flask app with venv activated
Just double-click this file or run it directly
"""

import subprocess
import sys
import os

# Get the venv Python executable path
venv_python = os.path.join(os.path.dirname(__file__), 'venv', 'Scripts', 'python.exe')

print("=" * 60)
print("🏥 Disease Prediction API - Auto Starter")
print("=" * 60)

# Check if venv Python exists
if not os.path.exists(venv_python):
    print("❌ Error: venv not found!")
    print(f"Looking for: {venv_python}")
    input("Press Enter to exit...")
    sys.exit(1)

print("✓ Virtual environment found")
print("✓ Starting Flask API...")
print("")

# Run Flask app using venv Python
try:
    subprocess.run([venv_python, 'app.py'], cwd=os.path.dirname(__file__))
except KeyboardInterrupt:
    print("\n✓ API stopped")
except Exception as e:
    print(f"❌ Error: {e}")
    input("Press Enter to exit...")
