@echo off
setlocal
cd /d "%~dp0"
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 goto error
)

echo [2/2] Installing required packages...
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
if errorlevel 1 goto error

echo Starting chat interface. Close this window to stop the server.
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false --server.port 8501
goto end

:error
echo.
echo Startup failed. Please verify that Python and network access are available.
pause
exit /b 1

:end
endlocal
