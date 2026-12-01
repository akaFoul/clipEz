# Registers (or updates) a daily Windows scheduled task that runs the campaign finder.
# Usage:  powershell -ExecutionPolicy Bypass -File schedule.ps1 [-Time 09:30]
param([string]$Time = "09:30")

$TaskName = "ClipHustle Campaign Finder"
$Script = Join-Path $PSScriptRoot "run_daily.cmd"

$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$Script`"" -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Daily -At $Time
# StartWhenAvailable: if the PC was off/asleep at that time, run as soon as it's back.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 20)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Daily scan of clipping campaigns; sends a Telegram digest." -Force | Out-Null

Get-ScheduledTask -TaskName $TaskName | Select-Object TaskName, State
Write-Host "Runs daily at $Time. Remove with: Unregister-ScheduledTask -TaskName '$TaskName' -Confirm:`$false"
