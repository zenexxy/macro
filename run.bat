@echo off
cd /d "%~dp0"
where py >nul 2>nul && (py main.py run) || (python main.py run)
pause
