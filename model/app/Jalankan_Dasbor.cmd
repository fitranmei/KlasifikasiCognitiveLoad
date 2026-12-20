@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Lingkungan Python belum tersedia. Ikuti README.md untuk instalasi.
  pause
  exit /b 1
)
"%PY%" -B verify_data.py
if errorlevel 1 (
  pause
  exit /b 1
)
echo Buka http://127.0.0.1:8508 di peramban. Tekan Ctrl+C untuk berhenti.
"%PY%" -B -m streamlit run app.py
if errorlevel 1 pause
