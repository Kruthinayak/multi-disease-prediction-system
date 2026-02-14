@echo off
REM Make Disease Predictions
REM This batch file activates venv and runs the prediction script

echo.
echo ========================================
echo Disease Prediction Script
echo ========================================
echo.
echo Activating virtual environment...
call .\venv\Scripts\activate

echo.
echo Running predictions...
python predict.py

pause
