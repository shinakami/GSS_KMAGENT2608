@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Please run 啟動聊天介面.bat once to create the environment.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.bdbu_agent.doctor --online
echo.
pause
endlocal
