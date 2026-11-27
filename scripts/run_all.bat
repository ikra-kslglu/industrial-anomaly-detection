@echo off
REM Full pipeline for one or more MVTec categories (Windows).
REM Usage:  scripts\run_all.bat bottle screw hazelnut carpet
REM Each category must already be extracted into data\mvtec_ad\<category>.
setlocal
set CATS=%*
if "%CATS%"=="" set CATS=bottle

for %%C in (%CATS%) do (
    echo.
    echo ================= %%C =================
    if not exist data\mvtec_ad\%%C (
        echo [skip] data\mvtec_ad\%%C not found
    ) else (
        anomalydet fit       --category %%C || goto :error
        anomalydet evaluate  --category %%C || goto :error
        anomalydet export    --category %%C || goto :error
        anomalydet benchmark --category %%C || goto :error
    )
)

echo.
anomalydet report
echo.
echo Done. Results are in the results\ folder.
exit /b 0

:error
echo.
echo *** A step failed. Copy the error above and share it. ***
exit /b 1
