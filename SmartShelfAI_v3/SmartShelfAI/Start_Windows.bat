@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 8501
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.11, the network, and the error above. See README.md.
pause
exit /b 1
