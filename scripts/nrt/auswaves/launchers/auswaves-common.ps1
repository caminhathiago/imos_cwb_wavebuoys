# Shared helpers for the AusWaves launcher scripts (dot-source this file).
#
#   Read-DotEnv      KEY="value" pairs from the repo .env + .env.<AUSWAVES_ENV> (as the Python code)
#   Get-LocalRoot    AUSWAVES_LOCAL_BASE + AUSWAVES_AWS_S3_PREFIX  (e.g. G:\auswaves_py_dev)
#   Get-LauncherSettings  KEY=value lines (python, step args, local root) for the .bat launcher
#   Send-OpsEmail    email AUSWAVES_OPS_EMAILS under the "three emails, then mute 7 days" rule
#                    (same rule and CSV format as wavebuoy_nrt/core/mute.py, one file per writer)
#
# Windows PowerShell 5.1 compatible.

Set-StrictMode -Version 2.0

function Read-DotEnv {
    <#
      .env layered with .env.<AUSWAVES_ENV> next to it (test / prod; the overlay wins), as
      wavebuoy_nrt/core/env.py. AUSWAVES_ENV: process environment, else .env. No AUSWAVES_ENV:
      .env only. A test environment pointing at the production prefix / AODN server throws.
    #>
    param([Parameter(Mandatory)] [string] $Path)
    $vars = Read-DotEnvFile -Path $Path
    $envName = [Environment]::GetEnvironmentVariable('AUSWAVES_ENV')
    if (-not $envName -and $vars.ContainsKey('AUSWAVES_ENV')) { $envName = $vars['AUSWAVES_ENV'] }
    if ($envName) {
        $envName = $envName.Trim().ToLower()
        if (@('test', 'prod') -notcontains $envName) { throw "AUSWAVES_ENV='$envName': expected test or prod" }
        $overlay = Join-Path (Split-Path $Path -Parent) ".env.$envName"
        if (Test-Path $overlay) {
            $o = Read-DotEnvFile -Path $overlay
            foreach ($k in $o.Keys) { $vars[$k] = $o[$k] }
        }
        $vars['AUSWAVES_ENV'] = $envName
        if ($envName -eq 'test') {
            $prefix = ("" + $vars['AUSWAVES_AWS_S3_PREFIX']).Trim().Trim('/') + '/'
            if ($prefix -eq 'auswaves/') { throw "AUSWAVES_ENV=test but AUSWAVES_AWS_S3_PREFIX is production (auswaves/)" }
            if (("" + $vars['AODN_FTP_TARGET']).Trim().ToLower() -eq 'aodn') { throw "AUSWAVES_ENV=test but AODN_FTP_TARGET=aodn" }
        }
    }
    return $vars
}

function Read-DotEnvFile {
    param([Parameter(Mandatory)] [string] $Path)
    $vars = @{}
    if (-not (Test-Path $Path)) { throw ".env not found: $Path" }
    foreach ($line in Get-Content -Path $Path -Encoding UTF8) {
        $t = $line.Trim()
        if ($t -eq '' -or $t.StartsWith('#') -or -not $t.Contains('=')) { continue }
        $i = $t.IndexOf('=')
        $key = $t.Substring(0, $i).Trim()
        $val = $t.Substring($i + 1).Trim()
        if ($val.StartsWith('"')) {
            $end = $val.IndexOf('"', 1)
            $val = if ($end -gt 0) { $val.Substring(1, $end - 1) } else { $val.Substring(1) }
        } elseif ($val.StartsWith("'")) {
            $end = $val.IndexOf("'", 1)
            $val = if ($end -gt 0) { $val.Substring(1, $end - 1) } else { $val.Substring(1) }
        } else {
            $hash = $val.IndexOf(' #')
            if ($hash -ge 0) { $val = $val.Substring(0, $hash).Trim() }
        }
        $vars[$key] = $val
    }
    return $vars
}

function Get-LocalRoot {
    param([Parameter(Mandatory)] [hashtable] $Env, [string] $Override)
    if ($Override) { return $Override.TrimEnd('\', '/') }
    $base = $Env['AUSWAVES_LOCAL_BASE']
    $prefix = $Env['AUSWAVES_AWS_S3_PREFIX']
    if (-not $base -or -not $prefix) { throw "AUSWAVES_LOCAL_BASE / AUSWAVES_AWS_S3_PREFIX not set in .env" }
    return (Join-Path $base ($prefix.Trim().Trim('/', '\'))).Replace('/', '\')
}

# launcher settings read from .env by auswaves-pipelines.bat (a variable already set in the
# process environment wins, e.g. for a one-off test)
$LauncherKeys = @('AUSWAVES_PYTHON', 'AUSWAVES_EXTRA_ARGS', 'AUSWAVES_LAUNCHER_NO_EMAIL', 'AUSWAVES_LOCAL_ROOT')

function Resolve-Python {
    <# AUSWAVES_PYTHON as a full path (a relative path is relative to the repo folder). #>
    param([string] $Value, [Parameter(Mandatory)] [string] $RepoDir)
    if (-not $Value) { return '' }
    $p = $Value.Replace('/', '\')
    if (-not [IO.Path]::IsPathRooted($p)) { $p = Join-Path $RepoDir $p }
    return $p
}

function Get-LauncherSettings {
    <#
      KEY=value lines for auswaves-pipelines.bat: the launcher keys above and every
      AUSWAVES_ARGS_<step> from .env (process environment first), AUSWAVES_PYTHON as a full
      path, plus LOCAL_ROOT (AUSWAVES_LOCAL_ROOT, else AUSWAVES_LOCAL_BASE + prefix).
    #>
    param([Parameter(Mandatory)] [string] $RepoDir)
    $envVars = Read-DotEnv -Path (Join-Path $RepoDir '.env')
    $keys = @($LauncherKeys) + @($envVars.Keys | Where-Object { $_ -like 'AUSWAVES_ARGS_*' })
    $out = [ordered]@{}
    foreach ($k in $keys) {
        $v = [Environment]::GetEnvironmentVariable($k)
        if (-not $v) { $v = $envVars[$k] }
        if ($v) { $out[$k] = $v }
    }
    if ($out.Contains('AUSWAVES_PYTHON')) { $out['AUSWAVES_PYTHON'] = Resolve-Python -Value $out['AUSWAVES_PYTHON'] -RepoDir $RepoDir }
    $override = if ($out.Contains('AUSWAVES_LOCAL_ROOT')) { $out['AUSWAVES_LOCAL_ROOT'] } else { '' }
    $out['LOCAL_ROOT'] = Get-LocalRoot -Env $envVars -Override $override
    # the environment the Python steps will load too (exported to them by the .bat)
    if ($envVars.ContainsKey('AUSWAVES_ENV')) { $out['AUSWAVES_ENV'] = $envVars['AUSWAVES_ENV'] }
    foreach ($k in $out.Keys) { "$k=$($out[$k])" }
}

function Split-Emails {
    param([string] $Value)
    if (-not $Value) { return @() }
    return @($Value.Replace(',', ';').Split(';') | ForEach-Object { $_.Trim() } | Where-Object { $_ })
}

# ---------------------------------------------------------------- mute state (CSV: key,sends,last_sent,muted_until)
$MaxSends = 3
$MutePeriod = [TimeSpan]::FromDays(7)

function Read-MuteState {
    param([string] $Path)
    $state = @{}
    if (Test-Path $Path) {
        foreach ($r in (Import-Csv -Path $Path)) {
            $state[$r.key] = [pscustomobject]@{
                sends       = [int]("0" + $r.sends)
                last_sent   = if ($r.last_sent) { [DateTimeOffset]::Parse($r.last_sent) } else { $null }
                muted_until = if ($r.muted_until) { [DateTimeOffset]::Parse($r.muted_until) } else { $null }
            }
        }
    }
    return $state
}

function Save-MuteState {
    param([string] $Path, [hashtable] $State)
    $dir = Split-Path $Path -Parent
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $lines = @('key,sends,last_sent,muted_until')
    foreach ($k in ($State.Keys | Sort-Object)) {
        $e = $State[$k]
        $ls = if ($e.last_sent) { $e.last_sent.ToString('yyyy-MM-ddTHH:mm:ss.ffffffzzz') } else { '' }
        $mu = if ($e.muted_until) { $e.muted_until.ToString('yyyy-MM-ddTHH:mm:ss.ffffffzzz') } else { '' }
        $lines += "$k,$($e.sends),$ls,$mu"
    }
    $tmp = "$Path.tmp"
    [IO.File]::WriteAllText($tmp, (($lines -join "`n") + "`n"), (New-Object Text.UTF8Encoding($false)))
    Move-Item -Path $tmp -Destination $Path -Force
}

function Send-OpsEmail {
    <#
      Sends one email to AUSWAVES_OPS_EMAILS unless $Key is muted.
      Returns a short outcome string. Throws if sending fails.
    #>
    param(
        [Parameter(Mandatory)] [hashtable] $Env,
        [Parameter(Mandatory)] [string] $MuteFile,
        [Parameter(Mandatory)] [string] $Key,
        [Parameter(Mandatory)] [string] $Subject,
        [Parameter(Mandatory)] [string] $Body,
        [string[]] $Attachments = @()
    )
    $now = [DateTimeOffset]::Now
    $state = Read-MuteState -Path $MuteFile
    $e = $state[$Key]
    if ($e -and $e.muted_until -and $now -lt $e.muted_until) {
        return "muted until $($e.muted_until.ToString('yyyy-MM-dd HH:mm zzz')) (3-email rule)"
    }
    $to = @(Split-Emails $Env['AUSWAVES_OPS_EMAILS'])
    if ($to.Count -eq 0) { return "AUSWAVES_OPS_EMAILS is not set -> no email" }
    $from = $Env['EMAIL_FROM']; $pass = $Env['EMAIL_FROM_APP_PASSWORD']
    if (-not $from -or -not $pass) { throw "EMAIL_FROM / EMAIL_FROM_APP_PASSWORD not set in .env" }

    $msg = New-Object System.Net.Mail.MailMessage
    $msg.From = $from
    foreach ($addr in $to) { $msg.To.Add($addr) }
    $msg.Subject = $Subject
    $msg.SubjectEncoding = [Text.Encoding]::UTF8
    $msg.Body = $Body
    $msg.BodyEncoding = [Text.Encoding]::UTF8
    foreach ($a in $Attachments) { if ($a -and (Test-Path $a)) { $msg.Attachments.Add((New-Object System.Net.Mail.Attachment($a))) } }
    $smtp = New-Object System.Net.Mail.SmtpClient('smtp.gmail.com', 587)
    $smtp.EnableSsl = $true
    $smtp.Timeout = 30000
    $smtp.Credentials = New-Object System.Net.NetworkCredential($from, $pass)
    try { $smtp.Send($msg) } finally { $msg.Dispose(); $smtp.Dispose() }

    if (-not $e) { $e = [pscustomobject]@{ sends = 0; last_sent = $null; muted_until = $null }; $state[$Key] = $e }
    if ($e.last_sent -and ($now - $e.last_sent) -gt $MutePeriod) { $e.sends = 0 }
    $e.sends += 1
    $e.last_sent = $now
    $outcome = "emailed $($to -join ', ')"
    if ($e.sends -ge $MaxSends) {
        $e.muted_until = $now.Add($MutePeriod)
        $e.sends = 0
        $outcome += "; now muted for 7 days"
    }
    Save-MuteState -Path $MuteFile -State $state
    return $outcome
}

function Get-Tail {
    param([string] $Path, [int] $Lines = 60)
    if ($Path -and (Test-Path $Path)) { return ((Get-Content -Path $Path -Tail $Lines -Encoding UTF8) -join "`r`n") }
    return "(no console output found at $Path)"
}
