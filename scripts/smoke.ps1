# Regression run of a title for a pull request: runs it for a fixed time, reads XCL's log and
# prints an `xcl-smoke` block to paste into the PR's "Regression run" section – once built
# from main, once from the PR's head commit (CONTRIBUTING.md, "What a PR needs to be merged").
#
#   .\scripts\smoke.ps1 -Game 'D:\Games\SomeTitle' [-Seconds 60] [-Xcl .\target\release\xcl.exe] [-Title <label>] [-OutDir <path>] [-StartupTimeoutSeconds 120] [-Repeat 1]
#
# The block's `title:` line is the first 8 hex digits of the SHA-256 of the game folder's name
# (trimmed, UTF-8), not the name itself, so PR descriptions do not name anyone's copy of a game (#677);
# -Title prints the given label instead. Use the same one for the main and the PR run.
#
# Smoke disables networking and uses the JIT path for unstaged titles. A staged pipeline corpus
# still gates launch; test its full preparation separately. Build first: cargo build --release -p xcl
param(
    [Parameter(Mandatory = $true)][string]$Game,
    [int]$Seconds = 60,
    [string]$Xcl,
    [string]$Title,
    [string]$OutDir,
    # Additional time for launcher work such as shader preparation before the guest timer starts.
    [ValidateRange(1,86400)][int]$StartupTimeoutSeconds = 120,
    [ValidateRange(1,2147483647)][int]$Repeat = 1
)
$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 leaves $PSScriptRoot empty in this script's parameter defaults when it is
# started with -File, so the default is set here
if (-not $Xcl) { $Xcl = Join-Path $PSScriptRoot '..\target\release\xcl.exe' }

# A native child can have a different current directory from the PowerShell location.
if ($Game -notmatch '^(?:[a-zA-Z]:[\\/]|[\\/]{2})') {
    $Game = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Game)
}

if ($Repeat -gt 1) {
    if ($OutDir) {
        for ($run = 1; $run -le $Repeat; $run++) {
            $destination = Join-Path $OutDir ('run-{0:d3}' -f $run)
            if (Test-Path -LiteralPath $destination) {
                throw "Repeat output destination already exists: $destination. Use a fresh -OutDir for each batch."
            }
        }
    }
    $runArgs = @{} + $PSBoundParameters
    $runArgs.Remove('Repeat')
    $failures = [System.Collections.Generic.List[string]]::new()
    for ($run = 1; $run -le $Repeat; $run++) {
        $runName = 'run-{0:d3}' -f $run
        $runDir = $null
        try {
            if ($OutDir) {
                $runDir = Join-Path $OutDir $runName
                $runArgs['OutDir'] = $runDir
            }
            & $PSCommandPath @runArgs
        } catch {
            $message = $_.Exception.Message
            $failures.Add("$runName failed. $message")
            if ($runDir) {
                try {
                    $null = New-Item -ItemType Directory -Path $runDir -Force
                    Set-Content -LiteralPath (Join-Path $runDir 'error.txt') -Value $message -Encoding utf8
                } catch {
                    $failures[$failures.Count - 1] += " Could not save the failure diagnostic. $($_.Exception.Message)"
                }
            }
        }
    }
    if ($failures.Count) {
        throw "$($failures.Count) of $Repeat smoke runs failed.`n$($failures -join "`n")"
    }
    return
}

if ($PSBoundParameters.ContainsKey('Title')) {
    $Title = $Title.Trim()
    # control, format and line/paragraph separator characters would split the line for pr_check.py
    if (-not $Title -or $Title -match '[\p{Cc}\p{Cf}\p{Zl}\p{Zp}`]') { throw '-Title must be one line of text without backticks' }
} else {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $digest = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes((Split-Path $Game -Leaf).Trim()))
    $sha.Dispose()
    $Title = -join ($digest[0..3] | ForEach-Object { $_.ToString('x2') })
}

if (-not (Test-Path $Xcl)) { throw "no $Xcl - build it first (cargo build --release -p xcl)" }
$Xcl = (Resolve-Path -LiteralPath $Xcl).ProviderPath
$root = Split-Path $PSScriptRoot -Parent
$commit = (git -C $root rev-parse HEAD).Trim()
$dirty = [bool](git -C $root status --porcelain --untracked-files=normal -- crates Cargo.toml Cargo.lock)

# Use ProcessStartInfo instead of Start-Process: the latter cannot build its
# environment block on Windows PowerShell 5.1 when PATH is present twice with
# different casing (which is possible on Windows).
$psi = New-Object System.Diagnostics.ProcessStartInfo
if ($Xcl -match '\.(cmd|bat)$') {
    $psi.FileName = 'cmd.exe'
    $psi.Arguments = '/c ""' + $Xcl + '" run "' + $Game + '""'
} else {
    $psi.FileName = $Xcl
    $psi.Arguments = 'run "' + $Game + '"'
}
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
$psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8
# Accessing EnvironmentVariables snapshots the parent environment. Set every smoke override here.
$psi.EnvironmentVariables['XCL_PREPARE'] = '0'
$psi.EnvironmentVariables['XCL_NETWORK'] = '0'
$psi.EnvironmentVariables['XCL_RUN_SECONDS'] = "$Seconds"
$psi.EnvironmentVariables['XCL_ACTIVITY'] = '1'
$p = New-Object System.Diagnostics.Process
$p.StartInfo = $psi
$null = $p.Start()
$stdoutTask = $p.StandardOutput.ReadToEndAsync()
$stderrTask = $p.StandardError.ReadToEndAsync()
if (-not $p.WaitForExit(($Seconds + $StartupTimeoutSeconds) * 1000)) {
    # xcl run is a launcher: the title is its child and inherits these output pipes.
    # Killing only the launcher leaves the title alive and ReadToEndAsync waiting forever.
    # taskkill /T works on Windows PowerShell 5.1 too (no Process.Kill(true) there).
    if (-not $p.HasExited) {
        & "$env:SystemRoot\System32\taskkill.exe" /PID $p.Id /T /F | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "could not terminate the XCL process tree (PID $($p.Id))" }
    }
    # A process may exit between the timeout and taskkill. Do not wait forever for
    # inherited pipes even if its descendants could no longer be found through it.
    if (-not $p.WaitForExit(10000) -or -not $stdoutTask.Wait(10000) -or -not $stderrTask.Wait(10000)) {
        throw 'XCL timed out and its process or output pipes did not close after termination'
    }
    $timedOut = $true
}
$p.WaitForExit()
$stdout = $stdoutTask.Result
$null = $stderrTask.Result

$logLine = ($stdout -split "`n" | Where-Object { $_ -match '^Log:\s+(.+)$' } | Select-Object -Last 1)
$code = if ($timedOut) { 'killed (no exit)' } else { '0x{0:x}' -f $p.ExitCode }
if (-not $logLine) {
    throw "XCL printed no log path (exit: $code).`nstdout:`n$stdout`nstderr:`n$($stderrTask.Result)"
}
$log = ($logLine -replace '^Log:\s+', '').Trim()
$text = Get-Content $log -Raw -Encoding utf8
if ([string]::IsNullOrWhiteSpace($text)) { throw "XCL log is empty: $log" }

$frames = if ($text -match '\((\d+) frames shown, (\d+) PresentX calls\)') { "$($Matches[1]) (PresentX $($Matches[2]))" } else { 'none logged (the run did not reach its end)' }
$presents = [regex]::Matches($text, 'activity \(2 s\): (\d+) presents') | ForEach-Object { [int]$_.Groups[1].Value }
$lastPresents = ($presents | Select-Object -Last 3) -join ' '
$commits = [regex]::Matches($text, 'memory: (\d+) MB committed') | ForEach-Object { [int]$_.Groups[1].Value }
$peak = if ($commits) { ($commits | Measure-Object -Maximum).Maximum } else { 'n/a' }
$removals = ([regex]::Matches($text, 'device removed')).Count
$crashes = ([regex]::Matches($text, 'unhandled exception|process ends with status')).Count
# the adapter XCL ran on (report.json next to the log; XCL removes the last run's at start),
# not the first one Windows lists – on a machine with an iGPU that is often not the one used
$gpu = $null
$coherent = 'n/a'
$report = Join-Path (Split-Path $log -Parent) 'report.json'
if (Test-Path $report) {
    try {
        $device = (Get-Content $report -Raw -Encoding utf8 | ConvertFrom-Json).d3d12
        $gpu = ($device.adapter -replace '\s*\([^()]*VRAM\)$', '')
        if ($null -ne $device.uma_mb) { $coherent = '{0} MB' -f [uint64]$device.uma_mb }
    } catch { }
}
if (-not $gpu) { $gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch 'Basic' } | Select-Object -First 1).Name }

if ($OutDir) {
    if (-not (Test-Path $OutDir)) {
        $null = New-Item -ItemType Directory -Path $OutDir -Force
    }
    $artifacts = (Get-Item -LiteralPath $OutDir).FullName
    $destLog = Join-Path $artifacts 'xcl.log'
    if (-not [string]::Equals((Get-Item -LiteralPath $log).FullName, $destLog, [StringComparison]::OrdinalIgnoreCase)) {
        Copy-Item -LiteralPath $log -Destination $destLog -Force
    }
    $destReport = Join-Path $artifacts 'report.json'
    if (Test-Path $report) {
        if (-not [string]::Equals((Get-Item -LiteralPath $report).FullName, $destReport, [StringComparison]::OrdinalIgnoreCase)) {
            Copy-Item -LiteralPath $report -Destination $destReport -Force
        }
    } elseif (Test-Path $destReport) {
        Remove-Item -LiteralPath $destReport -Force
    }
    $manifest = [ordered]@{
        commit         = $commit
        dirty          = $dirty
        gpu            = $gpu
        title          = $Title
        seconds        = $Seconds
        startup_timeout_seconds = $StartupTimeoutSeconds
        exit           = $code
        frames         = $frames
        presents       = $lastPresents
        peak_commit_mb = $peak
        removals       = $removals
        crashes        = $crashes
        input_schedule = $env:XCL_PRESS_AT
        data_root      = $env:XCL_DATA_ROOT
    }
    $manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutDir 'manifest.json') -Encoding utf8
}

@"
``````
xcl-smoke v1
commit: $commit$(if ($dirty) { ' (uncommitted changes)' })
gpu: $gpu
title: $Title
seconds: $Seconds
exit: $code
frames shown: $frames
presents per 2 s (last 3): $lastPresents
device removals: $removals
crashes: $crashes
peak commit: $peak MB
coherent memory: $coherent
``````
"@
