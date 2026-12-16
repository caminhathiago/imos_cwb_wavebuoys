@echo off
REM ===========================================================================
REM AusWaves pipelines launcher (Task Scheduler entry point)
REM
REM   auswaves-pipelines.bat chain           full chain (also: full), in order:
REM       sofar-raw, datawell-raw, omc-raw, qc, sofar-proc, datawell-proc, omc-proc,
REM       buoys-csv-publish, alerts, mem-plots
REM       (every step runs even if an earlier one failed; exit code = worst step)
REM   auswaves-pipelines.bat fast            fast chain = the full chain without alerts and
REM                                          mem-plots (own task, between the full runs)
REM       chain / fast take the lock <root>\state\chain.lock, so they never run at the same
REM       time: a run that finds it held is skipped (logged; exit 0); a lock older than
REM       LOCK_MAX_HOURS (a killed run) is taken over. Single scripts / aodn: no lock.
REM   auswaves-pipelines.bat aodn            AODN chain (own scheduled task): aodn-netcdf, aodn-ftp-push
REM   auswaves-pipelines.bat <name>          one script, e.g. sofar-raw, auswaves-sofar-raw or
REM                                          aodn-netcdf (scripts\nrt\aodn)
REM
REM Each step:
REM   * console output -> <root>\log_files\launcher\<script>_last.log (overwritten; the
REM     detailed logs are written by Python under <root>\log_files\YYYY\MM\DD)
REM   * one line per start/end -> <root>\log_files\launcher\launcher_history.log
REM   * auswaves-launcher-check.ps1 emails the ops list if Python did not report
REM     (python.exe missing, import error, crash before its own error handling)
REM
REM Exit codes: 0 ok, 1 site errors, 2 run failed, 3 did not start/report.
REM
REM Repository: the one this file is in (scripts\nrt\auswaves\launchers -> 4 levels up).
REM
REM Settings, in the repository .env + .env.<AUSWAVES_ENV> (test / prod overlay, see
REM wavebuoy_nrt\core\env.py; a variable already set in the environment wins, e.g. a one-off
REM   set AUSWAVES_ENV=test && auswaves-pipelines.bat chain):
REM   AUSWAVES_ENV          test / prod: which overlay is read (default: .env only)
REM   AUSWAVES_PYTHON       python.exe to run the scripts with  (REQUIRED; no default)
REM                         full path, or relative to the repository folder, e.g.
REM                         AUSWAVES_PYTHON='.imos_cwb_wavebuoys\Scripts\python.exe'
REM   AUSWAVES_LOCAL_ROOT   local root for the launcher logs/checks
REM                         (default: AUSWAVES_LOCAL_BASE + AUSWAVES_AWS_S3_PREFIX)
REM   AUSWAVES_EXTRA_ARGS   extra arguments for every script (e.g. --no-email)
REM   AUSWAVES_LAUNCHER_NO_EMAIL=1   the launcher check does not email
REM   AUSWAVES_ARGS_<name>  extra arguments for one script only, e.g.
REM                         AUSWAVES_ARGS_alerts=--no-email
REM (auswaves-pipelines.local.cmd is no longer used.)
REM ===========================================================================
setlocal EnableExtensions DisableDelayedExpansion
for %%I in ("%~dp0..\..\..\..") do set "REPO_DIR=%%~fI"
set "LAUNCHER_DIR=%~dp0"
if "%LAUNCHER_DIR:~-1%"=="\" set "LAUNCHER_DIR=%LAUNCHER_DIR:~0,-1%"

REM ---- settings from .env (single source of truth, same file as the Python code)
set "LOCAL_ROOT="
for /f "usebackq tokens=1,* delims==" %%A in (`powershell -NoProfile -ExecutionPolicy Bypass -Command ". '%LAUNCHER_DIR%\auswaves-common.ps1'; Get-LauncherSettings -RepoDir '%REPO_DIR%'"`) do set "%%A=%%B"
set "PYTHON_EXEC=%AUSWAVES_PYTHON%"

set "SCRIPT_DIR=%REPO_DIR%\scripts\nrt\auswaves"

set "CHAIN=sofar-raw datawell-raw omc-raw qc sofar-proc datawell-proc omc-proc buoys-csv-publish alerts mem-plots"
set "CHAIN_FAST=sofar-raw datawell-raw omc-raw qc sofar-proc datawell-proc omc-proc buoys-csv-publish"
set "CHAIN_AODN=aodn-netcdf aodn-ftp-push"
set "LOCK_MAX_HOURS=2"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "CHECK_FLAGS="
if "%AUSWAVES_LAUNCHER_NO_EMAIL%"=="1" set "CHECK_FLAGS=-NoEmail"

if "%~1"=="" (
    echo [ERROR] usage: auswaves-pipelines.bat ^<chain ^| full ^| fast ^| aodn ^| script name^>
    echo         scripts: %CHAIN%
    exit /b 2
)

if not defined LOCAL_ROOT (
    echo [ERROR] could not read the settings / local root from %REPO_DIR%\.env
    exit /b 3
)
set "LOG_DIR=%LOCAL_ROOT%\log_files\launcher"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "HISTORY=%LOG_DIR%\launcher_history.log"

if exist "%LAUNCHER_DIR%\auswaves-pipelines.local.cmd" (
    echo [%DATE% %TIME%] WARNING auswaves-pipelines.local.cmd is ignored: settings are read from %REPO_DIR%\.env >> "%HISTORY%"
)
if not defined PYTHON_EXEC (
    echo [ERROR] AUSWAVES_PYTHON is not set in %REPO_DIR%\.env
    echo [%DATE% %TIME%] ERROR AUSWAVES_PYTHON is not set in %REPO_DIR%\.env - nothing run >> "%HISTORY%"
    exit /b 3
)
if not exist "%PYTHON_EXEC%" (
    echo [ERROR] python not found: %PYTHON_EXEC% ^(AUSWAVES_PYTHON in .env^)
    echo [%DATE% %TIME%] ERROR python not found: %PYTHON_EXEC% ^(AUSWAVES_PYTHON in .env^) - nothing run >> "%HISTORY%"
    exit /b 3
)

pushd "%REPO_DIR%" || (echo [ERROR] repository folder not found: %REPO_DIR% & exit /b 3)

set "WORST=0"
set "MODE=%~1"
if /i "%MODE%"=="full" set "MODE=chain"
if /i "%MODE%"=="chain" (
    set "LABEL=CHAIN"
    set "STEPS=%CHAIN%"
    goto :locked_chain
)
if /i "%MODE%"=="fast" (
    set "LABEL=FAST CHAIN"
    set "STEPS=%CHAIN_FAST%"
    goto :locked_chain
)
if /i "%MODE%"=="aodn" (
    echo [%DATE% %TIME%] AODN CHAIN START env=%AUSWAVES_ENV% >> "%HISTORY%"
    for %%S in (%CHAIN_AODN%) do call :run %%S
    call :log_chain_end "AODN CHAIN"
    goto :done
)
call :run %~1
goto :done

REM ---------------------------------------------------------------- chain / fast (locked)
:locked_chain
call :acquire_lock "%LABEL%"
if errorlevel 1 goto :skipped
echo [%DATE% %TIME%] %LABEL% START env=%AUSWAVES_ENV% >> "%HISTORY%"
for %%S in (%STEPS%) do call :run %%S
call :log_chain_end "%LABEL%"
call :release_lock
goto :done

:skipped
echo [%DATE% %TIME%] %LABEL% SKIPPED: another chain holds the lock (%HOLDER%) >> "%HISTORY%"
echo [SKIPPED] %LABEL%: another chain holds the lock (%HOLDER%)

:done
popd
exit /b %WORST%


REM ---------------------------------------------------------------- chain lock
REM a folder: mkdir is atomic, so only one chain can create it
:acquire_lock
set "LOCK_DIR=%LOCAL_ROOT%\state\chain.lock"
set "HOLDER=unknown"
if not exist "%LOCAL_ROOT%\state" mkdir "%LOCAL_ROOT%\state"
mkdir "%LOCK_DIR%" 2>nul && goto :lock_taken
if exist "%LOCK_DIR%\owner.txt" set /p HOLDER=<"%LOCK_DIR%\owner.txt"
REM held: taken over only when older than LOCK_MAX_HOURS (the holder was killed)
powershell -NoProfile -Command "if (((Get-Date) - (Get-Item -LiteralPath '%LOCK_DIR%').CreationTime).TotalHours -ge %LOCK_MAX_HOURS%) { exit 0 } else { exit 1 }"
if errorlevel 1 exit /b 1
echo [%DATE% %TIME%] WARNING chain lock older than %LOCK_MAX_HOURS% h taken over (%HOLDER%) >> "%HISTORY%"
rd /s /q "%LOCK_DIR%" 2>nul
mkdir "%LOCK_DIR%" 2>nul || exit /b 1
:lock_taken
> "%LOCK_DIR%\owner.txt" echo %~1 started %DATE% %TIME%
exit /b 0

:release_lock
rd /s /q "%LOCK_DIR%" 2>nul
exit /b 0


REM ---------------------------------------------------------------- one script
:run
set "NAME=%~1"
if /i "%NAME:~0,9%"=="auswaves-" set "NAME=%NAME:~9%"
set "SCRIPT=auswaves-%NAME%"
set "SCRIPT_PATH=%SCRIPT_DIR%\%SCRIPT%.py"
if /i "%NAME:~0,5%"=="aodn-" (
    set "SCRIPT=%NAME%"
    set "SCRIPT_PATH=%REPO_DIR%\scripts\nrt\aodn\%NAME%.py"
)
if not exist "%SCRIPT_PATH%" (
    echo [ERROR] unknown script: %SCRIPT_PATH%
    echo [%DATE% %TIME%] %SCRIPT% UNKNOWN SCRIPT >> "%HISTORY%"
    call :worst 2
    exit /b 2
)
set "AUSWAVES_RUN_ID=%SCRIPT%-%RANDOM%%RANDOM%%RANDOM%"
set "CONSOLE_LOG=%LOG_DIR%\%SCRIPT%_last.log"
echo [%DATE% %TIME%] %SCRIPT% START run_id=%AUSWAVES_RUN_ID% >> "%HISTORY%"
echo [STARTED] %DATE% %TIME% %SCRIPT%

set "STEP_ARGS="
call set "STEP_ARGS=%%AUSWAVES_ARGS_%NAME%%%"
"%PYTHON_EXEC%" "%SCRIPT_PATH%" %AUSWAVES_EXTRA_ARGS% %STEP_ARGS% > "%CONSOLE_LOG%" 2>&1
set "RC=%ERRORLEVEL%"

powershell -NoProfile -ExecutionPolicy Bypass -File "%LAUNCHER_DIR%\auswaves-launcher-check.ps1" -Script "%SCRIPT%" -RunId "%AUSWAVES_RUN_ID%" -ExitCode %RC% -ConsoleLog "%CONSOLE_LOG%" -RepoDir "%REPO_DIR%" -LocalRoot "%LOCAL_ROOT%" %CHECK_FLAGS% >> "%HISTORY%" 2>&1
if errorlevel 3 set "RC=3"

echo [%DATE% %TIME%] %SCRIPT% END exit=%RC% >> "%HISTORY%"
echo [FINISHED] %DATE% %TIME% %SCRIPT% exit=%RC%
call :worst %RC%
exit /b %RC%

:worst
if %~1 GTR %WORST% set "WORST=%~1"
exit /b 0

:log_chain_end
echo [%DATE% %TIME%] %~1 END exit=%WORST% >> "%HISTORY%"
exit /b 0
