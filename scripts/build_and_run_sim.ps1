# Build the RISC-V firmware and run it on Renode's VexRiscv model (headless).
#   powershell -ExecutionPolicy Bypass -File scripts\build_and_run_sim.ps1 [-Images 100]
param([int]$Images = 0)

$ErrorActionPreference = "Stop"
$proj  = Split-Path $PSScriptRoot -Parent
$tools = Join-Path $env:LOCALAPPDATA "tinyml-tools"
$venv  = Join-Path $env:LOCALAPPDATA "venvs\tinyml-riscv\Scripts"
$build = Join-Path $tools "build\fw"   # outside OneDrive
$renode = Get-ChildItem (Join-Path $tools "renode") -Recurse -Filter renode.exe | Select-Object -First 1
$env:Path = "$venv;$env:Path"

$numArg = if ($Images -gt 0) { "-DFW_NUM_IMAGES=$Images" } else { "-DFW_NUM_IMAGES=" }
# Fresh configure each run (cheap; objects are reused) so path/option changes never leave a stale cache.
Remove-Item "$build\CMakeCache.txt" -ErrorAction SilentlyContinue
cmake -S "$proj\firmware" -B $build -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$proj\firmware\toolchain-riscv.cmake" $numArg | Out-Null
cmake --build $build
if ($LASTEXITCODE -ne 0) { throw "firmware build failed" }
(Get-Content "$build\size.txt") -replace '^.*[\\/](tinyml_fw\.elf)', '$1' | Set-Content "$proj\results\firmware_size.txt" -Encoding ascii

$elf = ("$build\tinyml_fw.elf") -replace "\\", "/"
$log = ("$proj\results\sim_uart.log") -replace "\\", "/"
if (Test-Path $log) { Remove-Item $log }

Write-Host "Running on Renode (VexRiscv rv32im)... this can take a few minutes."
$sw = [Diagnostics.Stopwatch]::StartNew()
Push-Location $renode.DirectoryName
$resc = ("$proj\firmware\renode\run.resc") -replace "\\", "/"
$p = Start-Process -FilePath $renode.FullName -WorkingDirectory $renode.DirectoryName -NoNewWindow -PassThru `
    -RedirectStandardOutput "$proj\results\renode_console.log" -RedirectStandardError "$proj\results\renode_stderr.log" `
    -ArgumentList @("--disable-gui", "--plain", "-P", "-1", "-e", "`"`$elf=@$elf; `$log=@$log; include @$resc`"")
if (-not $p.WaitForExit(3600 * 1000)) { $p.Kill(); throw "Renode did not finish within an hour" }
Pop-Location
Write-Host ("Renode finished in {0:N0} s (host time)." -f $sw.Elapsed.TotalSeconds)

& "$venv\python.exe" "$proj\scripts\parse_sim_log.py" $log
