<#
.SYNOPSIS
  Called by auswaves-pipelines.bat after each Python script.

  A script that ran normally writes its heartbeat (state\heartbeat\<script>.json) with the
  run id the launcher gave it (AUSWAVES_RUN_ID) and reports its own problems by email.
  If the heartbeat does NOT carry this run id, Python never got that far (python.exe
  missing, broken venv, import/syntax error, crash before the ops code) -> this script
  emails AUSWAVES_OPS_EMAILS with the console output ("three emails, then mute 7 days",
  state in <root>\alerts_state\ops\ops_launcher.csv).

  Exit code: 0 = the run reported normally, 3 = launcher-level failure.
#>
param(
    [Parameter(Mandatory)] [string] $Script,
    [Parameter(Mandatory)] [string] $RunId,
    [Parameter(Mandatory)] [int] $ExitCode,
    [Parameter(Mandatory)] [string] $ConsoleLog,
    [Parameter(Mandatory)] [string] $RepoDir,
    [string] $LocalRoot = '',
    [switch] $NoEmail
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'auswaves-common.ps1')

$envVars = Read-DotEnv -Path (Join-Path $RepoDir '.env')
$root = Get-LocalRoot -Env $envVars -Override $LocalRoot
$heartbeat = Join-Path $root "state\heartbeat\$Script.json"

$reported = $false
if (Test-Path $heartbeat) {
    try {
        $hb = Get-Content -Path $heartbeat -Raw -Encoding UTF8 | ConvertFrom-Json
        $reported = ($hb.run_id -eq $RunId)
    } catch { $reported = $false }
}
if ($reported) { exit 0 }

$hostName = $env:COMPUTERNAME
$when = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz')
$subject = "[AusWaves ops] $Script did not run ($hostName)"
$body = @"
$Script was started by auswaves-pipelines.bat at about $when on $hostName but did not
complete its normal reporting (no heartbeat for this run).

Exit code: $ExitCode   (3 or 9009 with 'cannot find' below = python.exe not found; 1 with a traceback = import/startup error)
Heartbeat checked: $heartbeat
Console output: $ConsoleLog

--- last lines of the console output ---
$(Get-Tail -Path $ConsoleLog -Lines 60)
"@

if ($NoEmail) {
    Write-Output "[launcher] $Script did not report (exit $ExitCode); email disabled"
    exit 3
}
try {
    $outcome = Send-OpsEmail -Env $envVars -MuteFile (Join-Path $root 'alerts_state\ops\ops_launcher.csv') `
        -Key "launcher|$Script" -Subject $subject -Body $body -Attachments @($ConsoleLog)
    Write-Output "[launcher] $Script did not report (exit $ExitCode): $outcome"
} catch {
    Write-Output "[launcher] $Script did not report (exit $ExitCode) and the email FAILED: $($_.Exception.Message)"
}
exit 3
