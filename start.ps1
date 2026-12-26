<#
  start.ps1 - Detect-Mafia: one-command setup and launch

  First run (internet required): checks Python, creates .venv, installs libraries,
  downloads the base model.
  Later runs (offline): starts the server and opens the UI in your browser.

  Usage (PowerShell, from the project folder):
    .\start.ps1                 # set up if needed, start server, open browser
    .\start.ps1 -Port 5050      # use another port
    .\start.ps1 -NoBrowser      # do not open the browser
    .\start.ps1 -Reinstall      # reinstall all libraries
    .\start.ps1 -SetupOnly      # set up only, do not start the server
    .\start.ps1 -Lan            # also reachable from other devices on the same network

  If you see "running scripts is disabled", double-click start.bat instead.
#>
param(
    [int]$Port = 5000,
    [switch]$NoBrowser,
    [switch]$Reinstall,
    [switch]$SetupOnly,
    [switch]$Lan
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

$Venv       = Join-Path $Root ".venv"
$Py         = Join-Path $Venv "Scripts\python.exe"
$Marker     = Join-Path $Venv ".objdet-installed"
$TorchPkgs  = @("torch==2.16.0", "torchvision==0.29.2")
$TorchIndex = "https://download.pytorch.org/whl/cpu"
$BaseModel  = Join-Path $Root "models\rtdetr_v2_r18vd\config.json"
$Url        = "http://127.0.0.1:$Port"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONIOENCODING = "utf-8"

function Write-Step($n, $msg) { Write-Host ""; Write-Host "[$n/5] $msg" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "      OK  $msg" -ForegroundColor Green }
function Write-Info($msg) { Write-Host "      ..  $msg" -ForegroundColor Gray }
function Stop-Setup($msg) {
    Write-Host ""
    Write-Host "  ERROR: $msg" -ForegroundColor Red
    Write-Host ""
    exit 1
}

function Get-PythonVersion($exe, $extra) {
    try {
        $v = & $exe @extra -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v -match '^3\.(\d+)$') { return [int]$Matches[1] }
    } catch { }
    return $null
}

function Find-Python {
    $cands = @(
        @{ exe = "py";      extra = @("-3") },
        @{ exe = "python";  extra = @() },
        @{ exe = "python3"; extra = @() }
    )
    foreach ($ver in "313", "312", "311", "310") {
        $p = Join-Path $env:LOCALAPPDATA "Programs\Python\Python$ver\python.exe"
        if (Test-Path $p) { $cands += @{ exe = $p; extra = @() } }
    }
    foreach ($c in $cands) {
        if (-not (Get-Command $c.exe -ErrorAction SilentlyContinue)) { continue }
        $minor = Get-PythonVersion $c.exe $c.extra
        if ($minor -ne $null -and $minor -ge 10) { return $c }
    }
    return $null
}

Write-Host ""
Write-Host "==============================================" -ForegroundColor White
Write-Host "   Detect-Mafia - setup + start"     -ForegroundColor White
Write-Host "==============================================" -ForegroundColor White

# ---------------------------------------------------------------- 1. Python
Write-Step 1 "Python"
if (Test-Path $Py) {
    Write-Ok "Virtual environment found (.venv)"
} else {
    $base = Find-Python
    if ($base -eq $null) {
        Write-Info "Python 3.10+ not found."
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Info "Installing Python 3.12 with winget (1-2 minutes)..."
            winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
            $env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
            $base = Find-Python
        }
        if ($base -eq $null) {
            Stop-Setup "Please install Python from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and run this again."
        }
    }
    $ver = & $base.exe @($base.extra) --version
    Write-Ok "Found $ver"
    Write-Info "Creating virtual environment (.venv)..."
    & $base.exe @($base.extra) -m venv $Venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Py)) { Stop-Setup "Could not create the virtual environment." }
    Write-Ok "Virtual environment created"
}

# ---------------------------------------------------------------- 2. Libraries
Write-Step 2 "Libraries (PyTorch, transformers, Flask, ONNX Runtime...)"
$want = (Get-FileHash (Join-Path $Root "requirements.txt")).Hash + "|" + ($TorchPkgs -join ",")
$have = if (Test-Path $Marker) { (Get-Content $Marker -Raw).Trim() } else { "" }
if ($have -eq $want -and -not $Reinstall) {
    Write-Ok "Already installed"
} else {
    Write-Info "First run can take 5-10 minutes (PyTorch is ~200 MB)..."
    & $Py -m pip install --upgrade pip --disable-pip-version-check -q
    if ($LASTEXITCODE -ne 0) { Stop-Setup "pip upgrade failed. Check your internet connection." }
    Write-Info "Installing PyTorch (CPU)..."
    & $Py -m pip install @TorchPkgs --index-url $TorchIndex --disable-pip-version-check -q
    if ($LASTEXITCODE -ne 0) { Stop-Setup "PyTorch install failed. Check your internet connection, then run: .\start.ps1 -Reinstall" }
    Write-Info "Installing remaining libraries..."
    & $Py -m pip install -r requirements.txt --disable-pip-version-check -q
    if ($LASTEXITCODE -ne 0) { Stop-Setup "Installing requirements.txt failed. Check your internet connection, then run: .\start.ps1 -Reinstall" }
    & $Py -c "import torch, transformers, flask, cv2, scipy, onnxruntime; print('      torch', torch.__version__, '| transformers', transformers.__version__)"
    if ($LASTEXITCODE -ne 0) { Stop-Setup "Libraries failed to import. Run: .\start.ps1 -Reinstall" }
    Set-Content -Path $Marker -Value $want -Encoding ascii
    Write-Ok "Libraries installed"
}

# ---------------------------------------------------------------- 3. Model
Write-Step 3 "Base model (RT-DETRv2 from Hugging Face)"
if (Test-Path $BaseModel) {
    Write-Ok "Already downloaded (models\rtdetr_v2_r18vd)"
} else {
    Write-Info "One-time download (~80 MB, internet required)..."
    & $Py download_model.py
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $BaseModel)) { Stop-Setup "Model download failed. Check your internet connection and try again." }
    Write-Ok "Model downloaded"
}
New-Item -ItemType Directory -Force (Join-Path $Root "data\images") | Out-Null
if (Test-Path (Join-Path $Root "models\custom\config.json")) {
    Write-Ok "Your trained model was found (models\custom)"
} else {
    Write-Info "No custom model yet - label images in the UI and click Train"
}

if ($SetupOnly) {
    Write-Host ""
    Write-Host "Setup complete. To start: .\start.ps1" -ForegroundColor Green
    exit 0
}

# ---------------------------------------------------------------- 4. Port check
Write-Step 4 "Server check (port $Port)"
$running = $false
try {
    $r = Invoke-WebRequest "$Url/api/images" -UseBasicParsing -TimeoutSec 2
    if ($r.StatusCode -eq 200) { $running = $true }
} catch { }
if ($running) {
    Write-Ok "Server is already running"
    if (-not $NoBrowser) { Start-Process $Url }
    Write-Host ""
    Write-Host "   Open in your browser:  $Url" -ForegroundColor Green
    Write-Host ""
    exit 0
}
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) { Stop-Setup "Port $Port is used by another program. Pick another port:  .\start.ps1 -Port 5050" }
Write-Ok "Port $Port is free"

# ---------------------------------------------------------------- 5. Start
Write-Step 5 "Starting server"
$env:OBJDET_PORT = "$Port"
$env:OBJDET_HOST = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
$proc = Start-Process -FilePath $Py -ArgumentList "app.py" -WorkingDirectory $Root -NoNewWindow -PassThru

$ready = $false
for ($i = 0; $i -lt 90; $i++) {
    if ($proc.HasExited) { break }
    try {
        $r = Invoke-WebRequest "$Url/api/images" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 1
}
if (-not $ready) {
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    Stop-Setup "The server did not start. See the error above."
}

if (-not $NoBrowser) { Start-Process $Url }

Write-Host ""
Write-Host "==============================================" -ForegroundColor Green
Write-Host "   Running!   Open:  $Url"                        -ForegroundColor Green
if ($Lan) {
    $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
        Select-Object -ExpandProperty IPAddress
    foreach ($ip in $ips) { Write-Host "   On your network:  http://${ip}:$Port" -ForegroundColor Green }
}
Write-Host "   Stop with Ctrl+C (or close this window)"        -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green
Write-Host ""

try {
    $proc.WaitForExit()
} finally {
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    Write-Host "Server stopped." -ForegroundColor Yellow
}
