# Whole pipeline: train -> export -> INT8 PTQ -> RISC-V firmware -> Renode -> metrics.
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 [-SkipTrain] [-Images 100]
param([switch]$SkipTrain, [int]$Images = 0)

$ErrorActionPreference = "Stop"
$proj = Split-Path $PSScriptRoot -Parent
$py = Join-Path $env:LOCALAPPDATA "venvs\tinyml-riscv\Scripts\python.exe"
$env:TF_CPP_MIN_LOG_LEVEL = "2"
Set-Location $proj

if (-not $SkipTrain) {
    Write-Host "== 1/4 Train FP32 ResNet-8 (PyTorch) =="
    & $py scripts\train.py
}
Write-Host "== 2/4 Export weights =="
& $py scripts\export_weights.py
Write-Host "== 3/4 Keras rebuild + INT8 PTQ + TFLite =="
& $py scripts\export_tflite.py
Write-Host "== 4/4 Build RISC-V firmware + run on Renode =="
powershell -ExecutionPolicy Bypass -File scripts\build_and_run_sim.ps1 -Images $Images
& $py scripts\make_report.py
