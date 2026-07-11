# ============================================
# HERETIC - Script di Installazione PowerShell
# ============================================
# Questo script:
# 1. Verifica se Python e' installato (PATH o .venv)
# 2. Crea l'ambiente virtuale .venv
# 3. Installa tutte le dipendenze
# 4. Installa Heretic dalla sorgente
# ============================================

# Configurazione
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ScriptDir ".venv"
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"
$PipExe = Join-Path $VenvDir "Scripts\pip.exe"
$HereticSrc = Join-Path $ScriptDir ""

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  HERETIC - Installazione Automatica" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Verifica Python - cerca nel PATH, poi nel .venv, poi cerca automaticamente
Write-Host "[1/5] Verifica Python..." -ForegroundColor Yellow

$pythonFound = $false
$pythonPath = $null

# 1. Prova nel PATH
try {
    $pythonVersion = python --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        $pythonFound = $true
        Write-Host "Python trovato nel PATH: $pythonVersion" -ForegroundColor Green
    }
} catch {}

# 2. Prova nel .venv
if (-not $pythonFound -and (Test-Path $PythonExe)) {
    try {
        $pythonVersion = & $PythonExe --version 2>&1
        if ($LASTEXITCODE -eq 0) {
            $pythonFound = $true
            Write-Host "Python trovato nel .venv: $pythonVersion" -ForegroundColor Green
        }
    } catch {}
}

# 3. Cerca automaticamente nelle posizioni comuni
if (-not $pythonFound) {
    Write-Host "Python non trovato nel PATH, cerco automaticamente..." -ForegroundColor Yellow
    
    $searchPaths = @(
        "$env:ProgramFiles\Python\Python312\python.exe",
        "$env:ProgramFiles\Python\Python311\python.exe",
        "$env:ProgramFiles\Python\Python310\python.exe",
        "${env:ProgramFiles(x86)}\Python\Python312\python.exe",
        "${env:ProgramFiles(x86)}\Python\Python311\python.exe",
        "${env:ProgramFiles(x86)}\Python\Python310\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe"
    )
    
    foreach ($path in $searchPaths) {
        if (Test-Path $path) {
            try {
                $pythonVersion = & $path --version 2>&1
                if ($LASTEXITCODE -eq 0) {
                    $pythonFound = $true
                    $pythonPath = $path
                    Write-Host "Python trovato: $pythonVersion in $path" -ForegroundColor Green
                    break
                }
            } catch {}
        }
    }
}

# 4. Se non trovato, esci con errore
if (-not $pythonFound) {
    Write-Host ""
    Write-Host "ERRORE: Python non trovato" -ForegroundColor Red
    Write-Host ""
    Write-Host "Opzioni:" -ForegroundColor Yellow
    Write-Host "  1. Installa Python da https://www.python.org/downloads/" -ForegroundColor White
    Write-Host "     (spunta 'Add Python to PATH')" -ForegroundColor White
    Write-Host "  2. Se Python e' gia' installato, specifica il percorso:" -ForegroundColor White
    Write-Host '     $env:PYTHON_PATH = "C:\per\corso\python.exe"' -ForegroundColor White
    Write-Host ""
    exit 1
}

# Se Python non e' nel PATH ma abbiamo un percorso, creiamo il venv con quello
if ($pythonPath -and -not (Test-Path $PythonExe)) {
    Write-Host ""
    Write-Host "[2/5] Creazione ambiente virtuale con Python trovato..." -ForegroundColor Yellow
    & $pythonPath -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRORE durante la creazione del venv" -ForegroundColor Red
        exit 1
    }
    Write-Host "Ambiente virtuale creato in: $VenvDir" -ForegroundColor Green
}

# Verifica venv esistente
Write-Host ""
Write-Host "[2/5] Verifica ambiente virtuale..." -ForegroundColor Yellow
if (Test-Path $PythonExe) {
    Write-Host "Ambiente virtuale gia' esistente in: $VenvDir" -ForegroundColor Green
    $reinstall = Read-Host "Reinstallare le dipendenze? (s/n)"
    if ($reinstall -eq "s") {
        Write-Host "Rimuovo vecchio ambiente virtuale..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force $VenvDir -ErrorAction SilentlyContinue
    } else {
        Write-Host "Saltato." -ForegroundColor Gray
    }
}

# Crea ambiente virtuale
if (-not (Test-Path $PythonExe)) {
    Write-Host ""
    Write-Host "[3/5] Creazione ambiente virtuale..." -ForegroundColor Yellow
    python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRORE durante la creazione del venv" -ForegroundColor Red
        exit 1
    }
    Write-Host "Ambiente virtuale creato in: $VenvDir" -ForegroundColor Green
}

# Aggiorna pip
Write-Host ""
Write-Host "[4/5] Aggiornamento pip..." -ForegroundColor Yellow
& $PythonExe -m pip install --upgrade pip 2>$null

# Installa dipendenze
Write-Host ""
Write-Host "[5/5] Installazione dipendenze..." -ForegroundColor Yellow

# Installa PyTorch con CUDA 11.8
Write-Host "Installazione PyTorch con CUDA 11.8..." -ForegroundColor Cyan
& $PipExe install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
if ($LASTEXITCODE -ne 0) {
    Write-Host "Avviso: Installazione PyTorch con CUDA fallita, provo senza CUDA..." -ForegroundColor Yellow
    & $PipExe install torch torchvision torchaudio
}

# Installa dipendenze da requirements.txt
$requirementsFile = Join-Path $ScriptDir "requirements.txt"
if (Test-Path $requirementsFile) {
    Write-Host "Installazione da requirements.txt..." -ForegroundColor Cyan
    & $PipExe install -r $requirementsFile
} else {
    Write-Host "File requirements.txt non trovato, installo manualmente..." -ForegroundColor Yellow
    & $PipExe install accelerate bitsandbytes datasets huggingface-hub immutabledict langdetect "lm-eval[hf]" numpy optuna peft psutil py-cpuinfo pydantic-settings questionary rich tomli-w tqdm "transformers[kernels]" gguf geom-median imageio matplotlib pacmap scikit-learn
}

# Installa Heretic dalla sorgente
Write-Host ""
Write-Host "Installazione Heretic da $HereticSrc..." -ForegroundColor Cyan
if (Test-Path $HereticSrc) {
    & $PipExe install -e $HereticSrc
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Heretic installato con successo!" -ForegroundColor Green
    } else {
        Write-Host "Avviso: Installazione Heretic dalla sorgente fallita" -ForegroundColor Yellow
    }
} else {
    Write-Host "Cartella Heretic non trovata in: $HereticSrc" -ForegroundColor Yellow
    Write-Host "Installazione Heretic saltata" -ForegroundColor Gray
}

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  Installazione completata!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Per avviare Heretic GUI:" -ForegroundColor Yellow
Write-Host "  cd `"$ScriptDir`""
Write-Host "  .venv\Scripts\python.exe heretic_gui.py"
Write-Host ""
Write-Host "Per avviare Heretic da riga di comando:" -ForegroundColor Yellow
Write-Host "  cd `"$ScriptDir`""
Write-Host "  .venv\Scripts\heretic.exe --help"
Write-Host ""
