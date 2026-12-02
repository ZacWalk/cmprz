# Sets up data/ for the experiments. Every file is checked against its MD5 sum,
# and rerunning the script redoes only missing or damaged files.
#   enwik9.zip  the Hutter Prize data from Matt Mahoney's site (322 MB)
#   enwik9      the first 10^9 bytes of the English Wikipedia dump of 2006-03-03
#   enwik8      the first 10^8 bytes of enwik9
#   census100   whole pages starting in enwik9 bytes 500,000,000 to 600,000,000,
#               where most of the auto-generated US census articles are
#   census10    whole pages starting in enwik9 bytes 520,000,000 to 530,000,000
# The census slices are cut by cmprz, so build it first (see README.md).
param(
  [string] $DataDir = '',
  [string] $Exe = ''
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # the progress bar makes Invoke-WebRequest very slow

$root = Split-Path $PSScriptRoot -Parent
if (-not $DataDir) { $DataDir = Join-Path $root 'data' }
$url = 'https://mattmahoney.net/dc/enwik9.zip'
$zipSize = 322592222
$md5 = @{
  enwik9    = 'e206c3450ac99950df65bf70ef61a12d'
  enwik8    = 'a1fa5ffddb56f4953e226637dabbb36a'
  census100 = '5b2521e2c0b8a2cbf86a6efecd9cb11b'
  census10  = 'e58a7d49f474abe9e8f1eccb0e019c15'
}

# True if the file exists with the right MD5 sum; a damaged file is deleted.
function Test-DataFile([string] $Name) {
  $path = Join-Path $DataDir $Name
  if (-not (Test-Path -LiteralPath $path)) { return $false }
  $hash = (Get-FileHash -LiteralPath $path -Algorithm MD5).Hash.ToLowerInvariant()
  if ($hash -eq $md5[$Name]) { return $true }
  Write-Warning "$Name has MD5 $hash instead of $($md5[$Name]); deleting it"
  Remove-Item -LiteralPath $path
  return $false
}

function Confirm-DataFile([string] $Name) {
  if (-not (Test-DataFile $Name)) { throw "$Name does not match its MD5 sum" }
  Write-Host "$Name ok"
}

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
$enwik9 = Join-Path $DataDir 'enwik9'
$zip = Join-Path $DataDir 'enwik9.zip'

if (Test-DataFile 'enwik9') {
  Write-Host 'enwik9 ok'
} else {
  if (-not (Test-Path -LiteralPath $zip) -or (Get-Item -LiteralPath $zip).Length -ne $zipSize) {
    Write-Host "downloading $url"
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
  }
  Write-Host 'extracting enwik9'
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $archive = [IO.Compression.ZipFile]::OpenRead($zip)
  try {
    [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('enwik9'), $enwik9, $true)
  } finally {
    $archive.Dispose()
  }
  if (-not (Test-DataFile 'enwik9')) {
    Remove-Item -LiteralPath $zip
    throw 'enwik9 from the zip does not match its MD5 sum; deleted the zip, rerun to download it again'
  }
  Write-Host 'enwik9 ok'
}

if (Test-DataFile 'enwik8') {
  Write-Host 'enwik8 ok'
} else {
  Write-Host 'writing enwik8'
  $src = [IO.File]::OpenRead($enwik9)
  $dst = [IO.File]::Create((Join-Path $DataDir 'enwik8'))
  try {
    $buffer = New-Object byte[] (1MB)
    $left = 100000000
    while ($left -gt 0) {
      $n = $src.Read($buffer, 0, [Math]::Min($buffer.Length, $left))
      if ($n -le 0) { throw 'enwik9 is too short' }
      $dst.Write($buffer, 0, $n)
      $left -= $n
    }
  } finally {
    $dst.Dispose()
    $src.Dispose()
  }
  Confirm-DataFile 'enwik8'
}

if (-not $Exe) {
  $Exe = 'build/release/cmprz.exe', 'build/release/cmprz' |
    ForEach-Object { Join-Path $root $_ } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
$slices = @(
  @{ Name = 'census100'; Offset = 500000000; Length = 100000000 },
  @{ Name = 'census10'; Offset = 520000000; Length = 10000000 })
foreach ($s in $slices) {
  if (Test-DataFile $s.Name) {
    Write-Host "$($s.Name) ok"
  } elseif (-not $Exe) {
    Write-Warning "$($s.Name) is cut by cmprz: build it (see README.md), then rerun this script"
  } else {
    & $Exe slice $enwik9 (Join-Path $DataDir $s.Name) $s.Offset $s.Length
    if ($LASTEXITCODE -ne 0) { throw "cmprz slice failed for $($s.Name)" }
    Confirm-DataFile $s.Name
  }
}
