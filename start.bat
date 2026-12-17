@echo off
title ApexTutor Launcher
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
if errorlevel 1 (
    echo.
    echo Startup failed. Check the messages above.
    pause
)
