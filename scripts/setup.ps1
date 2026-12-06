# One-time setup: virtual environment, Python packages, CIFAR-10.
# Run from the project folder in PowerShell:
#     powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# Needs Python 3.12 installed first (python.org installer, "Add python.exe to PATH" ticked).
#
# The venv lives OUTSIDE OneDrive (%LOCALAPPDATA%\venvs\tinyml-riscv) so OneDrive
# doesn't try to sync ~30k package files. Activate it with:
#     & "$env:LOCALAPPDATA\venvs\tinyml-riscv\Scripts\Activate.ps1"

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$venv = Join-Path $env:LOCALAPPDATA "venvs\tinyml-riscv"
if (-not (Test-Path $venv)) {
    # Find Python 3.12 even if this terminal predates the install (stale PATH).
    $base = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    $launcher = Join-Path $env:LOCALAPPDATA "Programs\Python\Launcher\py.exe"
    Write-Host "Creating venv at $venv with Python 3.12..."
    if (Test-Path $base) { & $base -m venv $venv }
    elseif (Test-Path $launcher) { & $launcher -3.12 -m venv $venv }
    elseif (Get-Command py -ErrorAction SilentlyContinue) { py -3.12 -m venv $venv }
    else { throw "Python 3.12 not found. Install it from python.org, then open a new terminal." }
}
$py = Join-Path $venv "Scripts\python.exe"

& $py -m pip install --upgrade pip
Write-Host "Installing PyTorch (CPU build)..."
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
Write-Host "Installing the rest..."
& $py -m pip install -r requirements.txt

& $py scripts\check_env.py
& $py scripts\download_data.py

Write-Host ""
Write-Host "Done. Activate the venv, then run a 1-epoch smoke test:"
Write-Host "    & `"$venv\Scripts\Activate.ps1`""
Write-Host "    python scripts\train.py --epochs 1 --run-name smoke"
