# ============================================
# HERETIC - Script di Installazione PowerShell
# ============================================
# Questo script:
# 1. Cerca un Python compatibile (3.10 - 3.12, preferisce 3.12)
# 2. Crea l'ambiente virtuale .venv
# 3. Installa PyTorch con CUDA 12.8
# 4. Installa Heretic e le sue dipendenze da pyproject.toml
# ============================================

# Configurazione
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ScriptDir ".venv"
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"
$PipExe = Join-Path $VenvDir "Scripts\pip.exe"

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  HERETIC - Installazione Automatica" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# ------------------------------------------------------------
# [1/5] Ricerca di un Python compatibile (3.10 - 3.12)
#       Python 3.13/3.14 non hanno wheel CUDA di PyTorch
#       e non sono supportati dal progetto.
# ------------------------------------------------------------
Write-Host "[1/5] Ricerca Python compatibile (3.10 - 3.12)..." -ForegroundColor Yellow

$pythonPath = $null

# 1. py launcher: preferisce 3.12, poi 3.11, poi 3.10
foreach ($v in @("3.12", "3.11", "3.10")) {
    try {
        $candidate = (& py "-$v" -c "import sys; print(sys.executable)" 2>$null | Select-Object -First 1)
        if ($LASTEXITCODE -eq 0 -and $candidate) {
            $pythonPath = $candidate.Trim()
            break
        }
    } catch {}
}

# 2. Percorsi comuni
if (-not $pythonPath) {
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
            $pythonPath = $path
            break
        }
    }
}

# 3. python nel PATH, ma solo se la versione e' 3.10 - 3.12
if (-not $pythonPath) {
    try {
        $pathPython = (Get-Command python -ErrorAction Stop).Source
        $pathVer = (& $pathPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null | Select-Object -First 1)
        if ($pathVer -in @("3.10", "3.11", "3.12")) {
            $pythonPath = $pathPython
        } else {
            Write-Host "Python nel PATH ($pathVer) non supportato: servono 3.10 - 3.12." -ForegroundColor Yellow
        }
    } catch {}
}

# 4. Se non trovato, esci con errore
if (-not $pythonPath) {
    Write-Host ""
    Write-Host "ERRORE: Python 3.10 - 3.12 non trovato" -ForegroundColor Red
    Write-Host ""
    Write-Host "Opzioni:" -ForegroundColor Yellow
    Write-Host "  1. Installa Python 3.12 da https://www.python.org/downloads/" -ForegroundColor White
    Write-Host "     (spunta 'Add Python to PATH')" -ForegroundColor White
    Write-Host "  2. Se Python e' gia' installato, specifica il percorso:" -ForegroundColor White
    Write-Host '     $env:PYTHON_PATH = "C:\per\corso\python.exe"' -ForegroundColor White
    Write-Host ""
    exit 1
}

$pythonVersion = (& $pythonPath --version 2>&1)
Write-Host "Python trovato: $pythonVersion in $pythonPath" -ForegroundColor Green

# ------------------------------------------------------------
# [2/5] Verifica ambiente virtuale esistente
# ------------------------------------------------------------
Write-Host ""
Write-Host "[2/5] Verifica ambiente virtuale..." -ForegroundColor Yellow

$skipVenv = $false
if (Test-Path $PythonExe) {
    $venvVer = (& $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null | Select-Object -First 1)
    if ($venvVer -notin @("3.10", "3.11", "3.12")) {
        Write-Host "Il .venv esistente usa Python $venvVer, non supportato. Lo ricreo..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force $VenvDir -ErrorAction SilentlyContinue
    } else {
        Write-Host "Ambiente virtuale gia' esistente in: $VenvDir (Python $venvVer)" -ForegroundColor Green
        $reinstall = Read-Host "Reinstallare le dipendenze? (s/n)"
        if ($reinstall -eq "s") {
            Write-Host "Rimuovo vecchio ambiente virtuale..." -ForegroundColor Yellow
            Remove-Item -Recurse -Force $VenvDir -ErrorAction SilentlyContinue
        } else {
            Write-Host "Saltato." -ForegroundColor Gray
            $skipVenv = $true
        }
    }
}

# ------------------------------------------------------------
# [3/5] Creazione ambiente virtuale
# ------------------------------------------------------------
if (-not $skipVenv -and -not (Test-Path $PythonExe)) {
    Write-Host ""
    Write-Host "[3/5] Creazione ambiente virtuale con $pythonVersion..." -ForegroundColor Yellow
    & $pythonPath -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRORE durante la creazione del venv" -ForegroundColor Red
        exit 1
    }
    Write-Host "Ambiente virtuale creato in: $VenvDir" -ForegroundColor Green
}

# ------------------------------------------------------------
# [4/5] Aggiornamento pip
# ------------------------------------------------------------
Write-Host ""
Write-Host "[4/5] Aggiornamento pip..." -ForegroundColor Yellow
& $PythonExe -m pip install --upgrade pip 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Avviso: Aggiornamento pip fallito, continuo..." -ForegroundColor Yellow
}

# ------------------------------------------------------------
# [5/5] Installazione dipendenze
# ------------------------------------------------------------
Write-Host ""
Write-Host "[5/5] Installazione dipendenze..." -ForegroundColor Yellow

# PyTorch con CUDA 12.8
Write-Host "Installazione PyTorch con CUDA 12.8..." -ForegroundColor Cyan
& $PipExe install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) {
    Write-Host "Avviso: Installazione PyTorch con CUDA fallita, provo senza CUDA..." -ForegroundColor Yellow
    Write-Host "Nota: su Windows la versione da PyPI e' solo CPU (niente GPU)." -ForegroundColor Yellow
    & $PipExe install torch torchvision torchaudio
}

# Heretic + dipendenze da pyproject.toml
Write-Host ""
Write-Host "Installazione Heretic da $ScriptDir..." -ForegroundColor Cyan
& $PipExe install -e $ScriptDir
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERRORE: Installazione Heretic fallita." -ForegroundColor Red
    exit 1
}
Write-Host "Heretic installato con successo!" -ForegroundColor Green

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
