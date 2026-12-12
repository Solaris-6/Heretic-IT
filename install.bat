@echo off
REM ============================================
REM HERETIC - Script di Installazione Automatica
REM ============================================
REM Questo script:
REM 1. Cerca un Python compatibile (3.10 - 3.12, preferisce 3.12)
REM 2. Crea l'ambiente virtuale .venv
REM 3. Installa PyTorch con CUDA 12.8
REM 4. Installa Heretic e le sue dipendenze da pyproject.toml
REM ============================================

setlocal enabledelayedexpansion

echo.
echo ============================================
echo   HERETIC - Installazione Automatica
echo ============================================
echo.

REM Configurazione
set "VENV_DIR=%~dp0.venv"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
set "PIP_EXE=%VENV_DIR%\Scripts\pip.exe"
REM Salvato fuori dai blocchi: %ProgramFiles(x86)% contiene parentesi
REM che romperebbero il parsing dentro un blocco ( ... ).
set "PF86=%ProgramFiles(x86)%"

REM ------------------------------------------------------------
REM [1/5] Ricerca di un Python compatibile (3.10 - 3.12)
REM       Python 3.13/3.14 non hanno wheel CUDA di PyTorch
REM       e non sono supportati dal progetto.
REM ------------------------------------------------------------
echo [1/5] Ricerca Python compatibile (3.10 - 3.12)...
set "PYTHON_CMD="

REM 1. py launcher: preferisce 3.12, poi 3.11, poi 3.10
for %%v in (3.12 3.11 3.10) do (
    if not defined PYTHON_CMD (
        py -%%v --version >nul 2>&1
        if not errorlevel 1 set "PYTHON_CMD=py -%%v"
    )
)

REM 2. Percorsi comuni
if not defined PYTHON_CMD (
    for %%v in (312 311 310) do (
        if not defined PYTHON_CMD (
            for %%p in ("%ProgramFiles%\Python\Python%%v\python.exe" "!PF86!\Python\Python%%v\python.exe" "%LocalAppData%\Programs\Python\Python%%v\python.exe") do (
                if not defined PYTHON_CMD if exist %%p set "PYTHON_CMD=%%~p"
            )
        )
    )
)

REM 3. python nel PATH, ma solo se la versione e' 3.10 - 3.12
if not defined PYTHON_CMD (
    python --version >nul 2>&1
    if not errorlevel 1 (
        for /f "tokens=2" %%a in ('python --version 2^>^&1') do set "PYVER=%%a"
        for %%v in (3.10 3.11 3.12) do (
            if not defined PYTHON_CMD if "!PYVER:~0,4!"=="%%v" set "PYTHON_CMD=python"
        )
        if not defined PYTHON_CMD echo Python nel PATH ^(!PYVER!^) non supportato: servono 3.10 - 3.12.
    )
)

REM 4. Se non trovato, esci con errore
if not defined PYTHON_CMD (
    echo.
    echo ERRORE: Python 3.10 - 3.12 non trovato
    echo.
    echo Opzioni:
    echo   1. Installa Python 3.12 da https://www.python.org/downloads/
    echo      ^(spunta "Add Python to PATH"^)
    echo   2. Se Python e' gia' installato, specifica il percorso:
    echo      set "PYTHON_PATH=C:\per\corso\python.exe"
    echo.
    pause
    exit /b 1
)

%PYTHON_CMD% --version

REM ------------------------------------------------------------
REM [2/5] Verifica ambiente virtuale esistente
REM ------------------------------------------------------------
echo.
echo [2/5] Verifica ambiente virtuale...
if exist "%PYTHON_EXE%" (
    set "VENV_VER="
    for /f "tokens=2" %%a in ('"%PYTHON_EXE%" --version 2^>^&1') do set "VENV_VER=%%a"
    set "VENV_OK="
    for %%v in (3.10 3.11 3.12) do if "!VENV_VER:~0,4!"=="%%v" set "VENV_OK=1"
    if not defined VENV_OK (
        echo Il .venv esistente usa Python !VENV_VER!, non supportato. Lo ricreo...
        rmdir /s /q "%VENV_DIR%" 2>nul
    ) else (
        echo Ambiente virtuale gia' esistente in: %VENV_DIR% ^(Python !VENV_VER!^)
        set /p REINSTALL="Reinstallare le dipendenze? (s/n): "
        if /i "!REINSTALL!"=="s" (
            echo Rimuovo vecchio ambiente virtuale...
            rmdir /s /q "%VENV_DIR%" 2>nul
        ) else (
            echo Saltato.
            goto :skip_venv
        )
    )
)

REM ------------------------------------------------------------
REM [3/5] Creazione ambiente virtuale
REM ------------------------------------------------------------
echo.
echo [3/5] Creazione ambiente virtuale...
%PYTHON_CMD% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo ERRORE durante la creazione del venv
    pause
    exit /b 1
)
echo Ambiente virtuale creato in: %VENV_DIR%

:skip_venv

REM ------------------------------------------------------------
REM [4/5] Aggiornamento pip
REM ------------------------------------------------------------
echo.
echo [4/5] Aggiornamento pip...
"%PYTHON_EXE%" -m pip install --upgrade pip
if errorlevel 1 (
    echo Avviso: Aggiornamento pip fallito, continuo...
)

REM ------------------------------------------------------------
REM [5/5] Installazione dipendenze
REM ------------------------------------------------------------
echo.
echo [5/5] Installazione dipendenze...

REM PyTorch con CUDA 12.8
echo Installazione PyTorch con CUDA 12.8...
"%PIP_EXE%" install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo Avviso: Installazione PyTorch con CUDA fallita, provo senza CUDA...
    echo Nota: su Windows la versione da PyPI e' solo CPU ^(niente GPU^).
    "%PIP_EXE%" install torch torchvision torchaudio
)

REM Heretic + dipendenze da pyproject.toml
echo.
echo Installazione Heretic da "%~dp0"...
"%PIP_EXE%" install -e "%~dp0"
if errorlevel 1 (
    echo ERRORE: Installazione Heretic fallita.
    pause
    exit /b 1
)
echo Heretic installato con successo!

echo.
echo ============================================
echo   Installazione completata!
echo ============================================
echo.
echo Per avviare Heretic GUI:
echo   cd "%~dp0"
echo   .venv\Scripts\python.exe heretic_gui.py
echo.
echo Per avviare Heretic da riga di comando:
echo   cd "%~dp0"
echo   .venv\Scripts\heretic.exe --help
echo.
pause
