param([switch]$Headless, [int]$Episodes = 10, [int]$Seed = 42, [switch]$Classic)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.12 and try again.' }
    } else {
        & python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.12 and try again.' }
    }
}
$ready = Join-Path $PSScriptRoot '.venv\mujoco-4.1.0-installed'
if (-not (Test-Path -LiteralPath $ready)) {
    & $python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency install failed. Check the pip output above.' }
    New-Item -ItemType File -Path $ready -Force | Out-Null
}
if ($Headless) {
    & $python grasp.py --headless --episodes $Episodes --seed $Seed
} elseif ($Classic) {
    & $python grasp.py --classic
} else {
    & $python grasp.py --seed $Seed
}
exit $LASTEXITCODE
