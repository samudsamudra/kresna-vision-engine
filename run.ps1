$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$venvPython = Join-Path $PSScriptRoot '.venv-ai\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    Write-Error 'Missing .venv-ai. Run .\setup.ps1 first.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    # Keep the project import path and ignore user-installed site packages.
    & $venvPython -E -s -m kresna @args
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $exitCode
