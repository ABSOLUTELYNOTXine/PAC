@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv-smollm2\Scripts\python.exe" (
    py -3.11 -m venv .venv-smollm2
    if errorlevel 1 goto :failed
)

".venv-smollm2\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-chat.txt
if errorlevel 1 goto :failed

".venv-smollm2\Scripts\python.exe" chat_smollm2.py %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

:failed
echo.
echo PAC-Rill could not start. Check the error above.
pause
exit /b 1
