@echo off
REM Double-click to run. Launches start.ps1 without PowerShell execution-policy issues.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
if errorlevel 1 pause
