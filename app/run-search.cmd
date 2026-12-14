@echo off
setlocal
chcp 65001 >nul
set "COURSE_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%COURSE_PYTHON%" set "COURSE_PYTHON=python"
"%COURSE_PYTHON%" -B "%~dp0app.py" %*
if errorlevel 1 pause
