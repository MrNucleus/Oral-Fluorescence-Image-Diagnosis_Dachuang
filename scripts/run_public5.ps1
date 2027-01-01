# Run from PowerShell. Always use a new output directory.
param(
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [string]$RunName = ("public5_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
)
$ErrorActionPreference = 'Stop'
if ($RunName -notmatch '^public5_[A-Za-z0-9_-]+$') { throw 'Expected public5_ followed by a run ID.' }
$DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $env:PYTHONUTF8 = '1'
    $python = '.\.venv\Scripts\python.exe'
    $out = "experiments/$RunName"
    if ((Test-Path $out) -or (Test-Path "reports/$RunName")) { throw 'Choose a new RunName.' }
    & $python -u scripts/prepare_public5.py $DataRoot $out
    if ($LASTEXITCODE) { throw 'Preparation failed.' }
    & $python -u scripts/train_public5.py $out
    if ($LASTEXITCODE) { throw 'Training failed.' }
    & $python -u scripts/evaluate_public5.py $out
    if ($LASTEXITCODE) { throw 'Evaluation failed.' }
    & $python scripts/plot_public5.py "$out/seed42" "reports/$RunName"
    if ($LASTEXITCODE) { throw 'Plotting failed.' }
    & $python scripts/audit_public5.py $out "reports/$RunName"
    if ($LASTEXITCODE) { throw 'Output verification failed.' }
} finally {
    Pop-Location
}
