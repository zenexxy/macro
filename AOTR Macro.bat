@echo off
rem Opens the AOTR Macro window (no console). Double-click this, or make a desktop shortcut to it.
cd /d "%~dp0"
where pyw >nul 2>nul && (start "" pyw gui.py & exit /b)
where pythonw >nul 2>nul && (start "" pythonw gui.py & exit /b)
echo Python was not found. Install it from python.org and tick "Add to PATH".
pause
