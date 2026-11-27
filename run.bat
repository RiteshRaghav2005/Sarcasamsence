@echo off
cd /d %~dp0
echo Installing requirements (needs internet only the first time)...
python -m pip install -q -r requirements.txt || py -m pip install -q -r requirements.txt
echo Starting SarcasmSense AI...
python app.py || py app.py
pause
