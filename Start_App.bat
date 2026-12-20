@echo off
title Fresh vs Rotten Produce App

cd /d "%~dp0"

echo Starting API Server...
start "Fresh Produce API" cmd /k "uvicorn src.api:app --host 127.0.0.1 --port 8000"

timeout /t 3 /nobreak >nul

echo Starting Streamlit App...
start "Fresh Produce App" cmd /k "streamlit run app/streamlit_app.py"

timeout /t 5 /nobreak >nul

start http://localhost:8501

exit

