@echo off
cd /d "%~dp0"
python -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
.venv\Scripts\python -m unittest discover -s tests -v || exit /b 1
echo Setup complete. Chalao: .venv\Scripts\activate ^&^& python demo.py
