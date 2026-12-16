<#
.SYNOPSIS
  Registers (or updates) the AusWaves scheduled tasks on the VM. Run once, in an
  elevated PowerShell, as the account the pipelines should run under:

      powershell -ExecutionPolicy Bypass -File register-tasks.ps1

  Tasks (Task Scheduler Library > auswaves, i.e. folder \auswaves\):
    "AusWaves chain"     hourly at hh:15 -> auswaves-pipelines.bat chain
                         (text_archive written well before the website reads it at hh:33)
                         no new instance while one is running; stopped after 2 h
    "AusWaves fast chain" hourly at hh:45 (-FastMinute) -> auswaves-pipelines.bat fast
                         (the chain without alerts / mem-plots: fresher text_archive files);
                         stopped after 25 min; never runs together with the full chain
                         (chain lock in auswaves-pipelines.bat: the later one is skipped)
    "AODN chain"         hourly at hh:00 -> auswaves-pipelines.bat aodn (netCDF products)
                         between the chains: after the fast chain has finished, before the
                         full chain starts; no new instance while one is running; stopped
                         after 40 min

  Start minutes: Sofar HDR records are labelled with the end of their 30-min sample and
  reach the API within ~10 min, so chains at hh:15 / hh:45 pick up the hh:00 / hh:30 records.
    "AusWaves watchdog"  every 30 min (hh:25, hh:55) -> auswaves-watchdog.ps1
                         stopped after 5 min

  Both run whether the user is logged on or not (you are asked for the account password,
  which Task Scheduler stores; nothing is written to disk by this script). Use -WhatIf to
  only print what would be registered.

  -LoggedOnOnly  run only while that user is logged on (no password stored; e.g. a developer
                 PC left logged in with the screen locked)
  -NoAodn        AusWaves only: the "AODN chain" task is not registered (an existing one is
                 left as it is) and the watchdog does not check the AODN heartbeats
  -NoFast        the "AusWaves fast chain" task is not registered (an existing one is left
                 as it is: disable or delete it in Task Scheduler)
  -FastMinute N  minute of the hour of the fast chain (default 45)
  The tasks wake the computer if it sleeps (when wake timers are allowed).

  Repository and python: the tasks run the repository this script is in (or -RepoDir).
  The launcher takes python.exe from AUSWAVES_PYTHON in that repository's .env (full path,
  or relative to the repository) -- checked before anything is registered.

  AusWaves-only clone on the VM (production AODN untouched), from its launchers folder:
      powershell -ExecutionPolicy Bypass -File register-tasks.ps1 -NoAodn -WhatIf
      powershell -ExecutionPolicy Bypass -File register-tasks.ps1 -NoAodn

  Developer PC example:
      powershell -ExecutionPolicy Bypass -File register-tasks.ps1 -LoggedOnOnly
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [string] $RepoDir = '',
    [string] $TaskFolder = '\auswaves\',
    [string] $User = "$env:USERDOMAIN\$env:USERNAME",
    [switch] $LoggedOnOnly,
    [switch] $NoAodn,
    [switch] $NoFast,
    [ValidateRange(0, 59)] [int] $FastMinute = 45
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'auswaves-common.ps1')

if (-not $RepoDir) { $RepoDir = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path }
$launchers = Join-Path $RepoDir 'scripts\nrt\auswaves\launchers'
$bat = Join-Path $launchers 'auswaves-pipelines.bat'
$watchdog = Join-Path $launchers 'auswaves-watchdog.ps1'
foreach ($f in @($bat, $watchdog, (Join-Path $RepoDir '.env'))) {
    if (-not (Test-Path $f)) { throw "not found: $f" }
}
$RepoDir = (Resolve-Path $RepoDir).Path.TrimEnd('\')

# ---------------------------------------------------------------- launcher settings
# what auswaves-pipelines.bat will use: AUSWAVES_PYTHON from this repository's .env
$dotEnv = Join-Path $RepoDir '.env'
$launcherPython = Resolve-Python -Value (Read-DotEnv -Path $dotEnv)['AUSWAVES_PYTHON'] -RepoDir $RepoDir
if (-not $launcherPython) {
    throw "AUSWAVES_PYTHON is not set in $dotEnv (e.g. AUSWAVES_PYTHON='.imos_cwb_wavebuoys\Scripts\python.exe')"
}
if (-not (Test-Path $launcherPython)) {
    throw "python not found: $launcherPython (AUSWAVES_PYTHON in $dotEnv)"
}
if (Test-Path (Join-Path $launchers 'auswaves-pipelines.local.cmd')) {
    Write-Warning 'launchers\auswaves-pipelines.local.cmd is no longer used (settings come from .env); you can delete it'
}

function New-RepeatingTrigger {
    param([datetime] $At, [timespan] $Every)
    # daily trigger repeating every $Every for 24 h (= forever); avoids the
    # "RepetitionDuration too large" problem of -Once with [TimeSpan]::MaxValue
    $t = New-ScheduledTaskTrigger -Daily -At $At
    $rep = New-ScheduledTaskTrigger -Once -At $At -RepetitionInterval $Every -RepetitionDuration (New-TimeSpan -Days 1)
    $t.Repetition = $rep.Repetition
    return $t
}

$today = (Get-Date).Date

# ---------------------------------------------------------------- chain
$chainAction = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument "/c `"`"$bat`" chain`"" -WorkingDirectory $RepoDir
$chainTrigger = New-RepeatingTrigger -At $today.AddMinutes(15) -Every (New-TimeSpan -Hours 1)
$chainSettings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) -StartWhenAvailable -DontStopOnIdleEnd `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun

# ---------------------------------------------------------------- fast chain
$fastAction = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument "/c `"`"$bat`" fast`"" -WorkingDirectory $RepoDir
$fastTrigger = New-RepeatingTrigger -At $today.AddMinutes($FastMinute) -Every (New-TimeSpan -Hours 1)
$fastSettings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 25) -StartWhenAvailable -DontStopOnIdleEnd `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun

# ---------------------------------------------------------------- AODN chain
$aodnAction = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument "/c `"`"$bat`" aodn`"" -WorkingDirectory $RepoDir
$aodnTrigger = New-RepeatingTrigger -At $today -Every (New-TimeSpan -Hours 1)
$aodnSettings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 40) -StartWhenAvailable -DontStopOnIdleEnd `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun

# ---------------------------------------------------------------- watchdog
$wdAction = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument ("-NoProfile -ExecutionPolicy Bypass -File `"$watchdog`" -RepoDir `"$RepoDir`"" + $(if ($NoAodn) { ' -NoAodn' } else { '' })) `
    -WorkingDirectory $RepoDir
$wdTrigger = New-RepeatingTrigger -At $today.AddMinutes(25) -Every (New-TimeSpan -Minutes 30)
$wdSettings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun

Write-Output ("Account: $User" + $(if ($LoggedOnOnly) { '  (only while logged on, no password stored)' } else { '' }))
Write-Output "Repo:     $RepoDir"
Write-Output "Python:   $launcherPython"
Write-Output "Chain:    cmd.exe /c `"$bat`" chain   (hourly at hh:15, 2 h limit, no overlap)"
if ($NoFast) {
    Write-Output 'Fast:     not registered (-NoFast)'
} else {
    Write-Output ("Fast:     cmd.exe /c `"$bat`" fast   (hourly at hh:{0:D2}, 25 min limit, no overlap with the chain)" -f $FastMinute)
}
if ($NoAodn) {
    Write-Output 'AODN:     not registered (-NoAodn)'
} else {
    Write-Output "AODN:     cmd.exe /c `"$bat`" aodn   (hourly at hh:00, 40 min limit, no overlap)"
}
Write-Output ("Watchdog: $watchdog   (every 30 min at hh:25/hh:55, 5 min limit)" + $(if ($NoAodn) { ' -NoAodn' } else { '' }))

$nTasks = 2 + $(if ($NoAodn) { 0 } else { 1 }) + $(if ($NoFast) { 0 } else { 1 })
if ($PSCmdlet.ShouldProcess("$TaskFolder ($nTasks tasks)", 'Register scheduled tasks')) {
    $aodnDesc = 'AODN hourly chain: netCDF products (bulk + spectra) from raw_data + qc; FTP push'
    $chainDesc = 'AusWaves hourly chain: sofar, datawell, omc raw; qc; sofar, datawell, omc proc; buoys csv publish; alerts; MEM plots'
    $wdDesc = 'AusWaves watchdog: emails the ops list if the chain heartbeats go stale'
    $fastDesc = 'AusWaves fast chain: raw, qc, proc, buoys csv publish (no alerts / MEM plots); skipped while the full chain runs'
    if ($LoggedOnOnly) {
        $principal = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Limited
        Register-ScheduledTask -TaskPath $TaskFolder -TaskName 'AusWaves chain' -Action $chainAction `
            -Trigger $chainTrigger -Settings $chainSettings -Principal $principal -Description $chainDesc -Force | Out-Null
        if (-not $NoFast) {
            Register-ScheduledTask -TaskPath $TaskFolder -TaskName 'AusWaves fast chain' -Action $fastAction `
                -Trigger $fastTrigger -Settings $fastSettings -Principal $principal -Description $fastDesc -Force | Out-Null
        }
        if (-not $NoAodn) {
            Register-ScheduledTask -TaskPath $TaskFolder -TaskName 'AODN chain' -Action $aodnAction `
                -Trigger $aodnTrigger -Settings $aodnSettings -Principal $principal -Description $aodnDesc -Force | Out-Null
        }
        Register-ScheduledTask -TaskPath $TaskFolder -TaskName 'AusWaves watchdog' -Action $wdAction `
            -Trigger $wdTrigger -Settings $wdSettings -Principal $principal -Description $wdDesc -Force | Out-Null
    } else {
        $cred = Get-Credential -UserName $User -Message 'Account the AusWaves tasks run under (password is stored by Task Scheduler)'
        $password = $cred.GetNetworkCredential().Password
        Register-ScheduledTask -TaskPath $TaskFolder -TaskName 'AusWaves chain' -Action $chainAction `
            -Trigger $chainTrigger -Settings $chainSettings -User $cred.UserName -Password $password -RunLevel Limited `
            -Description $chainDesc -Force | Out-Null
        if (-not $NoFast) {
            Register-ScheduledTask -TaskPath $TaskFolder -TaskName 'AusWaves fast chain' -Action $fastAction `
                -Trigger $fastTrigger -Settings $fastSettings -User $cred.UserName -Password $password -RunLevel Limited `
                -Description $fastDesc -Force | Out-Null
        }
        if (-not $NoAodn) {
            Register-ScheduledTask -TaskPath $TaskFolder -TaskName 'AODN chain' -Action $aodnAction `
                -Trigger $aodnTrigger -Settings $aodnSettings -User $cred.UserName -Password $password -RunLevel Limited `
                -Description $aodnDesc -Force | Out-Null
        }
        Register-ScheduledTask -TaskPath $TaskFolder -TaskName 'AusWaves watchdog' -Action $wdAction `
            -Trigger $wdTrigger -Settings $wdSettings -User $cred.UserName -Password $password -RunLevel Limited `
            -Description $wdDesc -Force | Out-Null
    }
    Get-ScheduledTask -TaskPath $TaskFolder | Select-Object TaskPath, TaskName, State | Format-Table -AutoSize
    Write-Output "Test now with:  Start-ScheduledTask -TaskPath '$TaskFolder' -TaskName 'AusWaves chain'"
}
