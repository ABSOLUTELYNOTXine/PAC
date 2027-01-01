@echo off
setlocal
cd /d "%~dp0"

if not exist "checkpoints\\pac-rill-chat-demo.pt" (
    echo Missing checkpoints\\pac-rill-chat-demo.pt
    echo Download and extract the pac-rill-chat-demo training artifact, or train a checkpoint locally.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto :failed
)

".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :failed

".venv\Scripts\python.exe" -m pac_rill.chat --checkpoint "checkpoints\pac-rill-chat-demo.pt" %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

:failed
echo.
echo PAC-Rill could not start. Check the error above.
pause
exit /b 1
