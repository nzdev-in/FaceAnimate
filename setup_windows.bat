@echo off
setlocal
cd /d "%~dp0"
echo ============================================
echo   FaceMotion setup (Windows, CPU, free)
echo ============================================

where git >nul 2>nul
if errorlevel 1 (
  echo [X] Git is not installed. Install it from https://git-scm.com/download/win and run this again.
  pause & exit /b 1
)
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo [!] ffmpeg not found. Install it with:   winget install Gyan.FFmpeg
  echo     then close and reopen this window and run setup again.
  pause & exit /b 1
)

set "PY="
py -3.10 --version >nul 2>nul
if not errorlevel 1 set "PY=py -3.10"
if defined PY goto havepy
py -3.9 --version >nul 2>nul
if not errorlevel 1 set "PY=py -3.9"
if defined PY goto havepy
python --version >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY (
  echo [!] Python 3.10 not found, using default python. If install fails, install Python 3.10 from python.org.
  goto havepy
)
echo [X] Python not found. Install Python 3.10 from https://www.python.org/downloads/release/python-31011/
pause & exit /b 1

:havepy
echo Using %PY%
if not exist venv %PY% -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip

if not exist LivePortrait git clone https://github.com/KwaiVGI/LivePortrait

echo Installing PyTorch (CPU build)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 ( echo [X] PyTorch install failed. & pause & exit /b 1 )

echo Installing LivePortrait requirements...
if exist LivePortrait\requirements_base.txt (
  pip install -r LivePortrait\requirements_base.txt
) else (
  pip install -r LivePortrait\requirements.txt
)
pip install onnxruntime flask requests huggingface_hub

echo Downloading model weights...
python download_weights.py
if errorlevel 1 ( echo [X] Weight download failed. Check your internet and run:  venv\Scripts\python download_weights.py & pause & exit /b 1 )

echo.
echo ============================================
echo   Setup complete. Start the app with run_windows.bat
echo ============================================
pause
