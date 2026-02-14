@echo off
REM Train Disease Prediction Model
REM This batch file activates venv and runs the training script

echo.
echo ========================================
echo Model Training Script
echo ========================================
echo.
echo Activating virtual environment...
call .\venv\Scripts\activate

echo.
echo Training model...
python model_simple.py

pause
