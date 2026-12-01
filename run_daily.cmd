@echo off
rem Daily campaign finder run (called by Windows Task Scheduler). Output goes to logs\.
cd /d "%~dp0"
if not exist logs mkdir logs
set PYTHONIOENCODING=utf-8
python -m finder run >> "logs\finder.log" 2>&1
