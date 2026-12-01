@echo off
rem ACE-Step Rust Native: hidden launch (setup runs visibly on first run only).
powershell -WindowStyle Hidden -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" %*
