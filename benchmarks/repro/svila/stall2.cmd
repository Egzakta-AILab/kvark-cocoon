@echo off
setlocal
REM Parameterized Svila stall / suspend determinism reproduction harness.
REM Required environment variables:
REM   SVILA_MODEL_DIR    Path to local Qwen4 NVFP4 checkpoint directory
REM   SVILA_BASELINE_EXE Path to baseline hive-serve.exe / cocoon-serve.exe binary
REM Optional environment variables:
REM   SVILA_EXE          Path to Svila-enabled binary (defaults to SVILA_BASELINE_EXE)
REM   SVILA_PROMPTS_DIR  Directory containing <kind>_<len>.jsonl prompt files (default: %~dp0prompts)
REM   SVILA_RESULTS_DIR  Output directory for JSON/log artifacts (default: %~dp0results)
REM   PYTHON             Python executable (default: python)

if "%PYTHON%"=="" set PYTHON=python
if "%SVILA_EXE%"=="" set SVILA_EXE=%SVILA_BASELINE_EXE%
if "%SVILA_RESULTS_DIR%"=="" set SVILA_RESULTS_DIR=%~dp0results
if not exist "%SVILA_RESULTS_DIR%" mkdir "%SVILA_RESULTS_DIR%"

if "%SVILA_MODEL_DIR%"=="" (
  echo ERROR: set SVILA_MODEL_DIR to your local model checkpoint directory.
  exit /b 2
)
if "%SVILA_BASELINE_EXE%"=="" (
  echo ERROR: set SVILA_BASELINE_EXE to your compiled serve binary.
  exit /b 2
)

pushd "%~dp0"
(
  "%PYTHON%" sha_check.py sha_final2 code 131072 128 svila=%SVILA_EXE%,HIVE_SVILA=1
  if exist "%SVILA_RESULTS_DIR%\sha_v4\code_131072_base.json" (
    "%PYTHON%" sha_cmp.py "%SVILA_RESULTS_DIR%\sha_v4\code_131072_base.json" "%SVILA_RESULTS_DIR%\sha_final2\code_131072_svila.json"
  )
  "%PYTHON%" stress_suspend.py stall2 stock_ref "%SVILA_BASELINE_EXE%" prose 4096 400 0 0
  set FREEZE_AT=4,17,30,43
  "%PYTHON%" stress_suspend.py stall2 stock_frozen "%SVILA_BASELINE_EXE%" prose 4096 400 4 12
  "%PYTHON%" sha_cmp.py "%SVILA_RESULTS_DIR%\stall2\stock_ref.json" "%SVILA_RESULTS_DIR%\stall2\stock_frozen.json"
  echo DONE
) > "%SVILA_RESULTS_DIR%\stall2.log" 2>&1
popd
endlocal
