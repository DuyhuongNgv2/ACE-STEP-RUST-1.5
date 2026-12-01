@echo off
rem ACE-Step Rust Native setup only (download locked checkpoint + verify).
powershell -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" -NoServe %*
if errorlevel 1 pause
