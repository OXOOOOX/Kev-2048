@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

set "workbench_python=.venv\Scripts\python.exe"
if exist "%workbench_python%" goto launch
for %%V in (3.12 3.13) do (
    py -%%V -V >nul 2>&1 && (
        set "workbench_python=py -%%V"
        goto launch
    )
)
set "workbench_python=python"

:launch
echo Starting the Kev 2048 workbench. Press Ctrl+C here to stop it.
%workbench_python% "workbench\live.py" --port-file ".local\workbench-port" --open-browser %*
set "workbench_status=%errorlevel%"
popd
if not "%workbench_status%"=="0" pause
exit /b %workbench_status%
