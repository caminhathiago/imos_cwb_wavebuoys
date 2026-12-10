<#
.SYNOPSIS
  AusWaves watchdog (own scheduled task, every 30 min).

  Checks the heartbeat of every chain script (<root>\state\heartbeat\<script>.json). A
  heartbeat older than -MaxAge (default 2 h 15 min: the hourly chain missed two runs) or
  missing means the chain is not running: hung, task disabled/deleted, VM restarted without
  the task, drive missing... -> email AUSWAVES_OPS_EMAILS ("three emails, then mute 7 days",
  state in <root>\alerts_state\ops\ops_watchdog.csv). One email per watchdog run lists all
  stale scripts.

  Problems *inside* a run are reported by the scripts themselves (ops email) and by
  auswaves-launcher-check.ps1; the watchdog only answers "is it running at all?".
  (It cannot report the VM itself being down.)

  -NoAodn  only the AusWaves chain is checked (machine without the "AODN chain" task;
           register-tasks.ps1 -NoAodn passes it)
#>
param(
    [string] $RepoDir = '',   # default: the repository this script is in
    [string] $LocalRoot = '',
    [int] $MaxAgeMinutes = 135,
    [switch] $NoEmail,
    [switch] $NoAodn
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'auswaves-common.ps1')
if (-not $RepoDir) { $RepoDir = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path }

$Chain = @('sofar-raw', 'datawell-raw', 'omc-raw', 'qc', 'sofar-proc', 'datawell-proc', 'omc-proc',
           'buoys-csv-publish', 'alerts', 'mem-plots') | ForEach-Object { "auswaves-$_" }
if (-not $NoAodn) {
    $Chain += @('aodn-netcdf', 'aodn-ftp-push')   # AODN chain (own task)
}

$envVars = Read-DotEnv -Path (Join-Path $RepoDir '.env')
$root = Get-LocalRoot -Env $envVars -Override $LocalRoot
$now = [DateTimeOffset]::Now
$logDir = Join-Path $root 'log_files\launcher'
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
$logFile = Join-Path $logDir 'watchdog.log'

$stale = @()
foreach ($script in $Chain) {
    $path = Join-Path $root "state\heartbeat\$script.json"
    if (-not (Test-Path $path)) { $stale += "$script : no heartbeat ($path)"; continue }
    try {
        $hb = Get-Content -Path $path -Raw -Encoding UTF8 | ConvertFrom-Json
        $finished = if ($hb.PSObject.Properties['finished_utc'] -and $hb.finished_utc) {
            [DateTimeOffset]::Parse($hb.finished_utc) } else { [DateTimeOffset]::Parse($hb.finished) }
        $age = $now - $finished
        if ($age.TotalMinutes -gt $MaxAgeMinutes) {
            $stale += ("{0} : last finished {1} ({2:N1} h ago, exit code {3})" -f $script,
                       $finished.ToLocalTime().ToString('yyyy-MM-dd HH:mm zzz'), $age.TotalHours, $hb.exit_code)
        }
    } catch {
        $stale += "$script : unreadable heartbeat ($($_.Exception.Message))"
    }
}

$stamp = $now.ToString('yyyy-MM-dd HH:mm:ss zzz')
if ($stale.Count -eq 0) {
    Add-Content -Path $logFile -Value "$stamp OK all $($Chain.Count) heartbeats fresh" -Encoding UTF8
    exit 0
}

$subject = "[AusWaves ops] pipelines not running on $env:COMPUTERNAME ($($stale.Count) script(s) stale)"
$body = @"
The AusWaves watchdog on $env:COMPUTERNAME found heartbeats older than $MaxAgeMinutes min (or missing) at ${stamp}:

$(($stale | ForEach-Object { "- $_" }) -join "`r`n`r`n")

Check the Task Scheduler task "AusWaves chain" (last run result, enabled, running/hung),
the launcher history ($logDir\launcher_history.log) and the run logs under $root\log_files.
"@

if ($NoEmail) {
    Add-Content -Path $logFile -Value "$stamp STALE $($stale.Count) (email disabled): $($stale -join ' | ')" -Encoding UTF8
    Write-Output $body
    exit 1
}
try {
    $outcome = Send-OpsEmail -Env $envVars -MuteFile (Join-Path $root 'alerts_state\ops\ops_watchdog.csv') `
        -Key 'watchdog|stale' -Subject $subject -Body $body
} catch {
    $outcome = "email FAILED: $($_.Exception.Message)"
}
Add-Content -Path $logFile -Value "$stamp STALE $($stale.Count): $outcome" -Encoding UTF8
Write-Output "[watchdog] $($stale.Count) stale: $outcome"
exit 1
