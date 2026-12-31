@echo off
setlocal
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 (echo Install failed.& exit /b 1)
python demo.py
if errorlevel 1 (echo Synthetic test failed.& exit /b 1)
echo Synthetic check passed. NO REAL CUSTOMER DATA.
pause
