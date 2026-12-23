@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv-ai\Scripts\python.exe" (
    echo Missing .venv-ai. Run .\setup.cmd first. 1>&2
    popd
    exit /b 1
)
".venv-ai\Scripts\python.exe" -E -s -m kresna %*
set "result=%errorlevel%"
popd
exit /b %result%
