[CmdletBinding()]
param(
    [string]$LogPath,
    [string]$CheckpointDir,
    [ValidateRange(1, 1440)]
    [int]$IntervalMinutes = 15,
    [ValidateRange(1, 1000)]
    [int]$TotalEpochs = 6
)

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $LogPath) {
    $LogPath = Join-Path $repoRoot 'artifacts\logs\project_split_length_stratified_seed42.log'
}
if (-not $CheckpointDir) {
    $CheckpointDir = Join-Path $repoRoot 'data\multilang\project_split\checkpoints\length_stratified_seed42'
}

if (-not (Test-Path -LiteralPath $LogPath -PathType Leaf)) {
    throw "Training log not found: $LogPath"
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;

public static class CodeSentinelPowerManagement
{
    private const uint EsContinuous = 0x80000000;
    private const uint EsSystemRequired = 0x00000001;

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint executionState);

    public static uint KeepSystemAwake()
    {
        return SetThreadExecutionState(EsContinuous | EsSystemRequired);
    }

    public static uint AllowSystemSleep()
    {
        return SetThreadExecutionState(EsContinuous);
    }
}
'@

$notifyIcon = New-Object System.Windows.Forms.NotifyIcon
$notifyIcon.Icon = [System.Drawing.SystemIcons]::Information
$notifyIcon.Text = 'CodeSentinel training monitor'
$notifyIcon.Visible = $true

function Get-TrainingSnapshot {
    $text = Get-Content -LiteralPath $LogPath -Raw
    $progressMatches = [regex]::Matches(
        $text,
        '(?im)epoch\s+(\d+)\s*\|\s*batch\s+(\d+)\s*/\s*(\d+)'
    )

    $snapshot = [ordered]@{
        Text = $text
        Epoch = 0
        Batch = 0
        BatchesPerEpoch = 0
        Progress = 0
        LatestPrAuc = $null
        BestPrAuc = $null
    }

    if ($progressMatches.Count -gt 0) {
        $progress = $progressMatches[$progressMatches.Count - 1]
        $snapshot.Epoch = [int]$progress.Groups[1].Value
        $snapshot.Batch = [int]$progress.Groups[2].Value
        $snapshot.BatchesPerEpoch = [int]$progress.Groups[3].Value
        $snapshot.Progress = [long](($snapshot.Epoch - 1) * $snapshot.BatchesPerEpoch + $snapshot.Batch)
    }

    $metricMatches = [regex]::Matches($text, '(?im)^\s*pr_auc\s*:\s*([0-9.]+)')
    if ($metricMatches.Count -gt 0) {
        $snapshot.LatestPrAuc = [double]$metricMatches[$metricMatches.Count - 1].Groups[1].Value
    }

    $bestMatches = [regex]::Matches($text, '(?im)NEW BEST validation pr_auc\s+([0-9.]+)')
    if ($bestMatches.Count -gt 0) {
        $snapshot.BestPrAuc = [double]$bestMatches[$bestMatches.Count - 1].Groups[1].Value
    }

    return [pscustomobject]$snapshot
}

function Format-RemainingTime {
    param([double]$Seconds)

    if ($Seconds -lt 3600) {
        return ('~{0}m' -f [math]::Max(1, [math]::Round($Seconds / 60)))
    }

    return ('~{0:0.0}h' -f ($Seconds / 3600))
}

function Send-ProgressNotification {
    param(
        [string]$ConsoleText,
        [string]$BalloonText,
        [string]$Title = 'CodeSentinel training'
    )

    $timestamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Write-Host "[$timestamp] $ConsoleText"
    $notifyIcon.BalloonTipTitle = $Title
    $notifyIcon.BalloonTipText = $BalloonText
    $notifyIcon.BalloonTipIcon = [System.Windows.Forms.ToolTipIcon]::Info
    $notifyIcon.ShowBalloonTip(10000)
}

try {
    $executionStateResult = [CodeSentinelPowerManagement]::KeepSystemAwake()
    if ($executionStateResult -eq 0) {
        $errorCode = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
        throw "Could not prevent idle sleep while monitoring (Win32 error $errorCode)."
    }

    $lastSnapshot = Get-TrainingSnapshot
    $lastSampleTime = Get-Date
    $totalBatches = 0
    $lastRate = $null

    if ($lastSnapshot.BatchesPerEpoch -gt 0) {
        $totalBatches = [long]($TotalEpochs * $lastSnapshot.BatchesPerEpoch)
    }

    Send-ProgressNotification `
        -ConsoleText "Monitoring every $IntervalMinutes minutes. Epoch $($lastSnapshot.Epoch)/$TotalEpochs, batch $($lastSnapshot.Batch)/$($lastSnapshot.BatchesPerEpoch)." `
        -BalloonText "Monitoring started: epoch $($lastSnapshot.Epoch)/$TotalEpochs, batch $($lastSnapshot.Batch)."

    while ($true) {
        Start-Sleep -Seconds ($IntervalMinutes * 60)
        $executionStateResult = [CodeSentinelPowerManagement]::KeepSystemAwake()
        if ($executionStateResult -eq 0) {
            $errorCode = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
            throw "Could not refresh the idle-sleep prevention request (Win32 error $errorCode)."
        }

        $snapshot = Get-TrainingSnapshot
        $now = Get-Date

        if ($snapshot.BatchesPerEpoch -gt 0) {
            $totalBatches = [long]($TotalEpochs * $snapshot.BatchesPerEpoch)
        }

        $elapsedSeconds = ($now - $lastSampleTime).TotalSeconds
        $progressDelta = $snapshot.Progress - $lastSnapshot.Progress
        if ($elapsedSeconds -gt 0 -and $progressDelta -gt 0) {
            $lastRate = $progressDelta / $elapsedSeconds
        }

        $remaining = 'ETA pending'
        if ($lastRate -and $snapshot.Progress -lt $totalBatches) {
            $remaining = Format-RemainingTime (($totalBatches - $snapshot.Progress) / $lastRate)
        }

        $validation = if ($null -ne $snapshot.LatestPrAuc) {
            'val PR-AUC {0:F4}' -f $snapshot.LatestPrAuc
        } else {
            'validation pending'
        }
        $best = if ($null -ne $snapshot.BestPrAuc) {
            'best {0:F4}' -f $snapshot.BestPrAuc
        } else {
            'best pending'
        }

        $progressText = "Epoch $($snapshot.Epoch)/$TotalEpochs, batch $($snapshot.Batch)/$($snapshot.BatchesPerEpoch); $validation; $best; ETA $remaining."
        $balloonText = "E$($snapshot.Epoch)/$TotalEpochs B$($snapshot.Batch)/$($snapshot.BatchesPerEpoch); $validation; ETA $remaining"

        $summaryPath = Join-Path $CheckpointDir 'supervisor_summary.json'
        $summary = $null
        if (Test-Path -LiteralPath $summaryPath -PathType Leaf) {
            $summary = Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json
        }

        if ($snapshot.Text -match '(?m)^TRAINING COMPLETE\s*$' -or ($summary -and $summary.completed)) {
            Send-ProgressNotification `
                -ConsoleText "Training completed. $progressText" `
                -BalloonText "Training completed. $validation; $best." `
                -Title 'CodeSentinel training complete'
            break
        }

        if ($summary -and -not $summary.completed) {
            Send-ProgressNotification `
                -ConsoleText "Training ended without success. $progressText" `
                -BalloonText "Training ended without success. $validation." `
                -Title 'CodeSentinel training stopped'
            break
        }

        Send-ProgressNotification -ConsoleText $progressText -BalloonText $balloonText
        $lastSnapshot = $snapshot
        $lastSampleTime = $now
    }
}
finally {
    [CodeSentinelPowerManagement]::AllowSystemSleep() | Out-Null
    $notifyIcon.Visible = $false
    $notifyIcon.Dispose()
}
