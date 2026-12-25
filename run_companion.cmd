@echo off
setlocal
REM Local Study Companion - Portable Windows CMD Launcher
REM Keeps all caches, temp files, models, and data inside the workspace directory (never C:\).

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

set "PIP_CACHE_DIR=%ROOT%\.cache\pip"
set "XDG_CACHE_HOME=%ROOT%\.cache\xdg"
set "HF_HOME=%ROOT%\models\huggingface"
set "HUGGINGFACE_HUB_CACHE=%ROOT%\models\huggingface\hub"
set "FASTEMBED_CACHE_PATH=%ROOT%\models\fastembed"
set "TORCH_HOME=%ROOT%\models\torch"
set "TEMP=%ROOT%\.cache\tmp"
set "TMP=%ROOT%\.cache\tmp"

for %%D in ("%PIP_CACHE_DIR%" "%XDG_CACHE_HOME%" "%HF_HOME%" "%HUGGINGFACE_HUB_CACHE%" "%FASTEMBED_CACHE_PATH%" "%TORCH_HOME%" "%TEMP%") do (
    if not exist "%%~D" mkdir "%%~D" >nul 2>&1
)

set "VENV_PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%VENV_PYTHON%" (
    echo Virtual environment not found at "%VENV_PYTHON%". Create it with "python -m venv .venv" first. 1>&2
    exit /b 1
)

"%VENV_PYTHON%" "%ROOT%\app.py" %*
exit /b %ERRORLEVEL%
