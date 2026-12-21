$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
Push-Location $PSScriptRoot
try {
    & "E:\reBot-DevArm-main\taskgeo_dual_windows\.venv-vlm\Scripts\python.exe" -X utf8 -u "$PSScriptRoot\run_real.py" @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
