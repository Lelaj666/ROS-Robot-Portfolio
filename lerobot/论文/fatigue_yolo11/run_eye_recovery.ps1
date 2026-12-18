param(
    [Parameter(Mandatory=$true)][string]$Source,
    [string]$Device = 'cpu'
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '../driver-fatigue-yolo11/.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Python environment missing at $pythonPath"
}
$resolvedSource = (Resolve-Path -LiteralPath $Source).Path
Push-Location -LiteralPath $projectRoot
try {
    $previousPythonPath = $env:PYTHONPATH
    $env:PYTHONPATH = (Join-Path $projectRoot '.runtime_deps')
    if ($previousPythonPath) { $env:PYTHONPATH += [IO.Path]::PathSeparator + $previousPythonPath }
    & $pythonPath -B -X utf8 video_processor.py --source $resolvedSource --config configs/video_processor.eye_recovery.yaml --device $Device
    if ($LASTEXITCODE -ne 0) { throw "Video inference failed, exit code $LASTEXITCODE" }
} finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
