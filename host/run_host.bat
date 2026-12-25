@echo off
cd /d "%~dp0"
python battery_host.py %*
if errorlevel 1 pause
