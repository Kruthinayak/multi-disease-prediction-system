@echo off
REM Start Disease Prediction Flask API
REM This batch file activates venv and runs the Flask app

echo.
echo ========================================
echo Flask API Startup Script
echo ========================================
echo.
echo Activating virtual environment...
call .\venv\Scripts\activate

echo.
echo Starting Flask API...
python app.py

pause
