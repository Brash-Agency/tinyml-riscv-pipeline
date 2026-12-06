# One-time setup of the embedded toolchain (Windows, no admin needed):
#   xPack riscv-none-elf-gcc, Renode (portable), TFLite Micro + its third-party deps,
#   CMake + Ninja (into the project venv).
# Everything goes to %LOCALAPPDATA%\tinyml-tools (outside OneDrive).
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_tools.ps1
#
# Note: Windows Smart App Control blocks TensorFlow's unsigned DLLs; it must be
# Off (Windows Security > App & browser control) or use WSL2 instead.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$GCC_VER    = "15.2.0-1"
$RENODE_VER = "1.17.1"

$tools = Join-Path $env:LOCALAPPDATA "tinyml-tools"
$venv  = Join-Path $env:LOCALAPPDATA "venvs\tinyml-riscv\Scripts"
New-Item -ItemType Directory -Force $tools | Out-Null
Set-Location $tools

& "$venv\python.exe" -m pip install -q cmake ninja

$gccDir = "xpack-riscv-none-elf-gcc-$GCC_VER"
if (-not (Test-Path $gccDir)) {
    Write-Host "Downloading RISC-V GCC $GCC_VER (~465 MB)..."
    Invoke-WebRequest "https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/download/v$GCC_VER/xpack-riscv-none-elf-gcc-$GCC_VER-win32-x64.zip" -OutFile gcc.zip -UseBasicParsing
    Expand-Archive gcc.zip -DestinationPath . -Force
    Remove-Item gcc.zip
}

if (-not (Test-Path renode)) {
    Write-Host "Downloading Renode $RENODE_VER..."
    Invoke-WebRequest "https://github.com/renode/renode/releases/download/v$RENODE_VER/renode-$RENODE_VER.windows-portable.zip" -OutFile renode.zip -UseBasicParsing
    Expand-Archive renode.zip -DestinationPath renode -Force
    Remove-Item renode.zip
}

if (-not (Test-Path tflite-micro)) {
    Write-Host "Cloning TFLite Micro..."
    git clone --depth 1 https://github.com/tensorflow/tflite-micro tflite-micro
}
$mk = "$tools\tflite-micro\tensorflow\lite\micro\tools\make"
& "$venv\python.exe" "$mk\download_dependencies.py" --downloads_dir "$mk\downloads" --tensorflow_root "$tools\tflite-micro\"

& "$tools\$gccDir\bin\riscv-none-elf-gcc.exe" --version | Select-Object -First 1
Write-Host "Toolchain ready in $tools"
