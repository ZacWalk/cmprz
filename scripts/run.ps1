# Runs cmprz evaluations in parallel and prints the summary lines.
# Each entry of -Runs is "tag|file|options"; per-class rows are appended to -Csv.
# -Parallel caps concurrent processes (each needs up to ~3 GB with default tables).
param(
  [Parameter(Mandatory)] [string[]] $Runs,
  [string] $Csv = 'results\classes.csv',
  [string] $Extra = '',
  [string] $Exe = '.\build\release\cmprz.exe',
  [int] $Parallel = 6
)
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force -Path results\logs | Out-Null
$logs = @()
$running = @()
foreach ($r in $Runs) {
  $tag, $file, $opts = $r -split '\|', 3
  $log = 'results\logs\' + (($tag + '_' + [IO.Path]::GetFileName($file)) -replace '[^\w.+-]', '_') + '.txt'
  $logs += $log
  $args = @('e', $file, "--tag=$tag", "--csv=$Csv") + (("$opts $Extra").Trim() -split '\s+' | Where-Object { $_ })
  while (@($running | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep -Milliseconds 500 }
  $running += Start-Process -FilePath $Exe -ArgumentList $args -NoNewWindow -PassThru -RedirectStandardOutput $log
}
$running | Wait-Process
foreach ($log in $logs) {
  $lines = @(Get-Content $log | Where-Object { $_ -match ' \| |^numeric|^neural|^verify' })
  if ($lines.Count -eq 0) { "FAILED (no output): $log" } else { $lines }
}
