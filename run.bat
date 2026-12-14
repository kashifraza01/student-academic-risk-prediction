@echo off
title Student Academic Risk Project
echo Checking and installing required packages...
python -m pip install -r requirements.txt --quiet
echo Starting Streamlit app...
python -m streamlit run app.py
pause
