[CmdletBinding()]
param(
    [string]$PythonExe,
    [switch]$Cpu,
    [switch]$RawOnly,
    [switch]$Dev
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$venv = Join-Path $PSScriptRoot '.venv-ai'
$venvPython = Join-Path $venv 'Scripts\python.exe'
$pythonProbe = 'import struct, sys, sysconfig; assert (3, 12) <= sys.version_info[:2] <= (3, 14) and sys.platform == "win32" and struct.calcsize("P") == 8 and sysconfig.get_platform() == "win-amd64" and not sysconfig.get_config_var("Py_GIL_DISABLED"); print(sys.executable)'

function Find-SupportedPython {
    param([string]$RequestedPath)

    if ($RequestedPath) {
        $candidates = @(Get-Item -LiteralPath $RequestedPath | Select-Object -ExpandProperty FullName)
    } else {
        $candidates = @(Get-Command python.exe -All -ErrorAction SilentlyContinue |
            Where-Object { $_.Source -notlike '*\WindowsApps\*' } |
            Select-Object -ExpandProperty Source)
        $localPaths = @($env:LOCALAPPDATA, (Join-Path $env:USERPROFILE 'AppData\Local')) |
            Select-Object -Unique
        foreach ($localPath in $localPaths) {
            $candidates += Join-Path $localPath 'Python\bin\python.exe'
            foreach ($minor in @('314', '313', '312')) {
                $digits = $minor.Substring(1)
                $candidates += Join-Path $localPath "Python\pythoncore-3.$digits-64\python.exe"
                $candidates += Join-Path $localPath "Programs\Python\Python$minor\python.exe"
            }
        }
        foreach ($launcher in @(Get-Command py.exe -All -ErrorAction SilentlyContinue)) {
            if ($launcher.Source -like '*\WindowsApps\*') {
                continue
            }
            foreach ($version in @('-3.14', '-3.13', '-3.12')) {
                try {
                    $resolved = $pythonProbe | & $launcher.Source $version -I - 2>$null
                    if ($LASTEXITCODE -eq 0 -and $resolved) { $candidates += $resolved }
                } catch {
                    continue
                }
            }
        }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            try {
                $resolved = $pythonProbe | & $candidate -I - 2>$null
                if ($LASTEXITCODE -eq 0 -and $resolved) { return $resolved }
            } catch {
                continue
            }
        }
    }
    throw 'Supported Python: Windows x64 CPython 3.12 to 3.14. Pass -PythonExe with the full path to python.exe.'
}

function Invoke-VenvPython {
    & $venvPython -I @args
    if ($LASTEXITCODE -ne 0) {
        throw "Virtual environment command failed (exit $LASTEXITCODE). See the output above."
    }
}

function Invoke-PythonProbe {
    param([string]$Code)

    $Code | & $venvPython -I -
    if ($LASTEXITCODE -ne 0) {
        throw "Python environment check failed (exit $LASTEXITCODE)."
    }
}

if ($Cpu -and $RawOnly) {
    throw 'Choose one dependency profile: -Cpu or -RawOnly.'
}

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    $basePython = Find-SupportedPython $PythonExe
    & $basePython -I -m venv $venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        throw 'Could not create .venv-ai. See the Python venv output above.'
    }
} elseif ($PythonExe) {
    # Changing a venv's base interpreter in place can leave incompatible binary modules.
    $expectedBase = Find-SupportedPython $PythonExe
    $actualBase = Invoke-PythonProbe 'import sys; print(sys._base_executable)'
    if ($actualBase -ne $expectedBase) {
        throw '.venv-ai already uses a different base interpreter. Rename the old .venv-ai before recreating it.'
    }
}

try {
    Invoke-PythonProbe $pythonProbe
} catch {
    throw '.venv-ai has an unsupported or broken interpreter. Rename it and rerun setup with -PythonExe.'
}
Invoke-PythonProbe 'import sys; assert sys.prefix != sys.base_prefix; print(sys.version)'
Invoke-VenvPython -m pip --version

$pypi = 'https://pypi.org/simple'
$pipInstall = @('-m', 'pip', 'install', '--disable-pip-version-check', '--only-binary=:all:')
Invoke-VenvPython @pipInstall --index-url $pypi -r (Join-Path $PSScriptRoot 'requirements-raw.txt')
if (-not $RawOnly) {
    $wheel = if ($Cpu) { 'cpu' } else { 'cu130' }
    $torchIndex = "https://download.pytorch.org/whl/$wheel"
    Invoke-VenvPython @pipInstall --index-url $torchIndex "torch==2.13.0+$wheel" "torchvision==0.28.0+$wheel"
    Invoke-VenvPython @pipInstall --index-url $pypi -r (Join-Path $PSScriptRoot 'requirements.txt')
}
if ($Dev) {
    Invoke-VenvPython @pipInstall --index-url $pypi -r (Join-Path $PSScriptRoot 'requirements-dev.txt')
}
Invoke-VenvPython -m pip check
Invoke-PythonProbe 'import cv2, dotenv, numpy; lines = cv2.getBuildInformation().splitlines(); assert any(line.strip().startswith("FFMPEG:") and "YES" in line for line in lines); print("OpenCV FFmpeg backend available")'
if (-not $RawOnly) {
    Invoke-PythonProbe 'import lap, torch, torchvision; print("PyTorch CUDA runtime:", torch.version.cuda, "| CUDA available:", torch.cuda.is_available())'
}
Write-Host 'Setup complete. Run .\run.cmd doctor to check the runtime and camera configuration.'
