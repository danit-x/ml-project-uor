@echo off
rem Double-click to open the URLSentra demo UI (app.py) in the browser.
rem Needs the project's .venv with streamlit installed and saved_models\ from `python main.py`.
title URLSentra
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The Python environment .venv was not found in %CD%.
    echo Create it first: python -m venv .venv, then .venv\Scripts\pip install -r requirements.txt streamlit
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import streamlit" 2>nul || (
    echo streamlit is not installed. Run: .venv\Scripts\pip install streamlit
    pause
    exit /b 1
)
if not exist "saved_models\manifest.json" (
    echo The trained models are missing. Run: .venv\Scripts\python.exe main.py
    pause
    exit /b 1
)

echo Starting URLSentra. Your browser opens by itself; the first load takes about a minute.
echo Keep this window open while you use the app. Close it to stop URLSentra.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false
pause
