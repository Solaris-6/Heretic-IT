@echo off
REM ============================================
REM HERETIC - Script di Installazione Automatica
REM ============================================
REM Questo script:
REM 1. Verifica se Python e' installato (PATH o .venv)
REM 2. Crea l'ambiente virtuale .venv
REM 3. Installa tutte le dipendenze
REM 4. Installa Heretic dalla sorgente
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
set "HERETIC_SRC=%~dp0src\heretic"

REM Verifica Python - cerca nel PATH, poi nel .venv, poi cerca automaticamente
echo [1/5] Verifica Python...

REM 1. Prova nel PATH
set "PYTHON_FOUND="
python --version >nul 2>&1
if not errorlevel 1 (
    for /f "tokens=2" %%a in ('python --version 2^>^&1') do set "PYTHON_VERSION=%%a"
    set "PYTHON_FOUND=1"
    echo Python trovato nel PATH: !PYTHON_VERSION!
)

REM 2. Prova nel .venv
if not defined PYTHON_FOUND (
    if exist "%PYTHON_EXE%" (
        for /f "tokens=2" %%a in ('"%PYTHON_EXE%" --version 2^>^&1') do set "PYTHON_VERSION=%%a"
        set "PYTHON_FOUND=1"
        echo Python trovato nel .venv: !PYTHON_VERSION!
    )
)

REM 3. Cerca automaticamente nelle posizioni comuni
if not defined PYTHON_FOUND (
    echo Python non trovato nel PATH, cerco automaticamente...
    
    REM Cerca Python 3.10-3.12 nelle posizioni comuni
    for %%v in (312 311 310) do (
        if not defined PYTHON_FOUND (
            REM Cerca in Program Files
            for %%p in ("%ProgramFiles%\Python\Python%%v\python.exe" "%ProgramFiles(x86)%\Python\Python%%v\python.exe") do (
                if exist %%p (
                    for /f "tokens=2" %%a in ('%%p --version 2^>^&1') do set "PYTHON_VERSION=%%a"
                    set "PYTHON_FOUND=1"
                    set "PYTHON_PATH=%%~p"
                    echo Python trovato: !PYTHON_VERSION! in %%~p
                )
            )
            REM Cerca in AppData\Local\Programs\Python
            for %%p in ("%LocalAppData%\Programs\Python\Python%%v\python.exe") do (
                if exist %%p (
                    for /f "tokens=2" %%a in ('%%p --version 2^>^&1') do set "PYTHON_VERSION=%%a"
                    set "PYTHON_FOUND=1"
                    set "PYTHON_PATH=%%~p"
                    echo Python trovato: !PYTHON_VERSION! in %%~p
                )
            )
        )
    )
)

REM 4. Se trovato fuori dal PATH, usalo per creare il venv
if not defined PYTHON_FOUND (
    echo.
    echo ERRORE: Python non trovato
    echo.
    echo Opzioni:
    echo   1. Installa Python da https://www.python.org/downloads/
    echo      (spunta "Add Python to PATH")
    echo   2. Se Python e' gia' installato, specifica il percorso:
    echo      set "PYTHON_PATH=C:\per\corso\python.exe"
    echo.
    pause
    exit /b 1
)

REM Se Python non e' nel PATH ma abbiamo un percorso, creiamo il venv con quello
if not defined PYTHON_FOUND (
    echo Uso Python da: %PYTHON_PATH%
    "%PYTHON_PATH%" -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERRORE durante la creazione del venv
        pause
        exit /b 1
    )
    echo Ambiente virtuale creato in: %VENV_DIR%
    goto :skip_venv_check
)

REM Verifica se esiste gia' il venv
echo.
echo [2/5] Verifica ambiente virtuale...
if exist "%PYTHON_EXE%" (
    echo Ambiente virtuale gia' esistente in: %VENV_DIR%
    set /p REINSTALL="Reinstallare le dipendenze? (s/n): "
    if /i "!REINSTALL!"=="s" (
        echo Rimuovo vecchio ambiente virtuale...
        rmdir /s /q "%VENV_DIR%" 2>nul
    ) else (
        echo Saltato.
        goto :skip_venv
    )
)

REM Crea ambiente virtuale
echo.
echo [3/5] Creazione ambiente virtuale...
python -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo ERRORE durante la creazione del venv
    pause
    exit /b 1
)
echo Ambiente virtuale creato in: %VENV_DIR%

:skip_venv
:skip_venv_check

REM Aggiorna pip
echo.
echo [4/5] Aggiornamento pip...
"%PYTHON_EXE%" -m pip install --upgrade pip
if errorlevel 1 (
    echo Avviso: Aggiornamento pip fallito, continuo...
)

REM Installa dipendenze
echo.
echo [5/5] Installazione dipendenze...

REM Installa PyTorch con CUDA 11.8 (modifica se necessario)
echo Installazione PyTorch con CUDA 11.8...
"%PIP_EXE%" install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 (
    echo Avviso: Installazione PyTorch fallita, provo senza CUDA...
    "%PIP_EXE%" install torch torchvision torchaudio
)

REM Installa le altre dipendenze dal file requirements.txt
if exist "%~dp0requirements.txt" (
    echo Installazione da requirements.txt...
    "%PIP_EXE%" install -r "%~dp0requirements.txt"
) else (
    echo File requirements.txt non trovato, installo manualmente...
    "%PIP_EXE%" install accelerate bitsandbytes datasets huggingface-hub immutabledict langdetect "lm-eval[hf]" numpy optuna peft psutil py-cpuinfo pydantic-settings questionary rich tomli-w tqdm "transformers[kernels]" gguf geom-median imageio matplotlib pacmap scikit-learn
)

REM Installa Heretic dalla sorgente
echo.
echo Installazione Heretic da %HERETIC_SRC%...
if exist "%HERETIC_SRC%" (
    "%PIP_EXE%" install -e "%~dp0"
    if errorlevel 1 (
        echo Avviso: Installazione Heretic dalla sorgente fallita, provo con pip direct...
        "%PIP_EXE%" install -e .
    ) else (
        echo Heretic installato con successo!
    )
) else (
    echo Cartella Heretic non trovata in: %HERETIC_SRC%
    echo Installazione Heretic saltata
)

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
