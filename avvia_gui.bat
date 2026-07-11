@echo off
REM ============================================
REM HERETIC GUI - Avvio Rapido
REM ============================================
REM Doppio clic per avviare la GUI Heretic
REM ============================================

cd /d "%~dp0"
.venv\Scripts\python.exe heretic_gui.py
pause
