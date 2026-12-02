<#
.SYNOPSIS
Starts the llama.cpp router server (llama-server.exe) natively on Windows with the configuration of a computer.

.DESCRIPTION
The configuration directory contains the same files as the Docker configurations of the other computers:
- config.ini: server-wide settings in a [*] section. In the Docker image llama-server reads them from
  /etc/llama.cpp/config.ini; on Windows there is no such default, so this script passes them as arguments.
  A relative models-preset path is relative to the configuration directory.
- the preset file that config.ini names (models-preset): the models and their settings.
- an env file (default llama-cpp.env in the configuration directory) with KEY=VALUE lines, e.g. LLAMA_API_KEY.
  They are set as environment variables of the server and never printed.

The models are in the Hugging Face cache that the Docker containers also use (default
%USERPROFILE%\.cache\huggingface\hub, or HF_HUB_CACHE if set; passed to llama-server as HF_HUB_CACHE and LLAMA_CACHE),
so each model is stored only once. When a container downloads to that cache, its snapshot entries are WSL symbolic
links to the blobs, which Windows programs cannot open. Before starting the server, this script replaces them with
hard links to the same blobs, which work on both sides and take no extra space.

The server runs in the foreground until it is stopped (Ctrl+C), so that the console or the scheduled task
(register-autostart.ps1) controls it.

.EXAMPLE
.\start-llama-server.ps1 -ConfigDir ..\llama-cpp-t550\windows -EnvFile ..\llama-cpp\llama-cpp.env
#>
param(
    [Parameter(Mandatory = $true)][string]$ConfigDir,
    [string]$EnvFile = "",
    [string]$InstallDir = "$env:LOCALAPPDATA\llama.cpp",
    [string]$Version = "",       # installed version directory, e.g. b11262-cuda-13.4 (default: current.txt)
    [string]$ModelCache = "",    # Hugging Face hub cache (default: HF_HUB_CACHE, or %USERPROFILE%\.cache\huggingface\hub)
    [string]$LogFile = "",       # llama-server's own log file, in addition to the console
    [string[]]$ExtraArgs = @()   # further llama-server arguments
)
$ErrorActionPreference = "Stop"
$ConfigDir = (Resolve-Path $ConfigDir).Path

if (-not $Version) { $Version = (Get-Content (Join-Path $InstallDir "current.txt") -ErrorAction Stop).Trim() }
$exe = Get-ChildItem -Path (Join-Path $InstallDir $Version) -Recurse -Filter "llama-server.exe" | Select-Object -First 1
if (-not $exe) { throw "llama-server.exe not found in $InstallDir\$Version; run install-llama-cpp.ps1 first." }

# Environment: the env file, then defaults for what it does not set.
if (-not $EnvFile) { $EnvFile = Join-Path $ConfigDir "llama-cpp.env" }
if (Test-Path $EnvFile) {
    foreach ($line in Get-Content $EnvFile) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            Set-Item -Path "Env:$($Matches[1])" -Value ($Matches[2].Trim('"').Trim("'"))
        }
    }
    Write-Output "Environment from $EnvFile"
} else {
    Write-Output "No env file ($EnvFile); the server runs without an API key unless LLAMA_API_KEY is set."
}
if (-not $ModelCache) {
    $ModelCache = if ($env:HF_HUB_CACHE) { $env:HF_HUB_CACHE } else { Join-Path $env:USERPROFILE ".cache\huggingface\hub" }
}
$env:HF_HUB_CACHE = $ModelCache
$env:LLAMA_CACHE = $ModelCache

function Get-WslSymlinkTarget([string]$path) {
    # The target of a WSL symbolic link (reparse tag IO_REPARSE_TAG_LX_SYMLINK = 0xA000001D), or $null for anything
    # else. Its reparse data is a 4-byte version followed by the UTF-8 target; fsutil prints it as a hex dump.
    $out = & fsutil reparsepoint query $path 2>$null
    if ($LASTEXITCODE -ne 0 -or -not ($out -match '0xa000001d')) { return $null }
    $bytes = [Collections.Generic.List[byte]]::new()
    foreach ($line in $out) {
        $m = [regex]::Match($line, '^\s*[0-9a-fA-F]{4}:\s+((?:[0-9a-fA-F]{2} {1,2}){1,16})')
        if ($m.Success) {
            foreach ($h in ($m.Groups[1].Value -split '\s+' | Where-Object { $_ })) { $bytes.Add([Convert]::ToByte($h, 16)) }
        }
    }
    if ($bytes.Count -le 4) { return $null }
    return [Text.Encoding]::UTF8.GetString($bytes.ToArray(), 4, $bytes.Count - 4)
}

function Convert-WslSymlinks([string]$cache) {
    # Replace the WSL symbolic links in the snapshots of the cache with hard links to the files they point to
    # (following chains, e.g. to the shared blobs of newer huggingface_hub versions).
    if (-not (Test-Path $cache)) { return }
    $links = Get-ChildItem -Path $cache -Directory -Filter "models--*" | ForEach-Object {
        $snapshots = Join-Path $_.FullName "snapshots"
        if (Test-Path $snapshots) {
            Get-ChildItem -Path $snapshots -Recurse -Force -File -Attributes ReparsePoint -ErrorAction SilentlyContinue
        }
    }
    $converted = 0
    foreach ($link in $links) {
        $target = $link.FullName
        for ($i = 0; $i -lt 8; $i++) {
            $next = Get-WslSymlinkTarget $target
            if ($null -eq $next) { break }
            $target = [IO.Path]::GetFullPath((Join-Path (Split-Path $target -Parent) ($next -replace '/', '\')))
        }
        if ($target -eq $link.FullName -or -not (Test-Path -LiteralPath $target -PathType Leaf)) {
            if ($target -ne $link.FullName) { Write-Warning "Cannot convert $($link.FullName): $target is missing" }
            continue
        }
        Remove-Item -LiteralPath $link.FullName -Force
        New-Item -ItemType HardLink -Path $link.FullName -Target $target | Out-Null
        $converted++
    }
    if ($converted) { Write-Output "Replaced $converted WSL symbolic links in $cache with hard links" }
}
Convert-WslSymlinks $ModelCache
# Keep more JIT-compiled CUDA kernels than the driver's default, for GPUs without native kernels in the build.
if (-not $env:CUDA_CACHE_MAXSIZE) { $env:CUDA_CACHE_MAXSIZE = "4294967296" }

# config.ini [*] -> arguments. An option is a flag if llama-server's help lists it without an argument placeholder.
$help = (& $exe.FullName --help 2>&1) -join "`n"
function Test-TakesValue([string]$name) {
    $m = [regex]::Match($help, "(?m)(?:^|[ ,])--$([regex]::Escape($name))(?=[ ,\n])( [^ ,\n-][^ ,\n]*)?")
    if (-not $m.Success) { throw "llama-server has no option --$name (from config.ini)" }
    return $m.Groups[1].Success
}
$serverArgs = @()
$inGlobal = $false
foreach ($line in Get-Content (Join-Path $ConfigDir "config.ini")) {
    $line = $line.Trim()
    if ($line -eq "" -or $line.StartsWith(";") -or $line.StartsWith("#")) { continue }
    if ($line -match '^\[(.+)\]$') { $inGlobal = ($Matches[1] -eq "*"); continue }
    if (-not $inGlobal -or $line -notmatch '^([a-z0-9-]+)\s*=\s*(.*)$') { continue }
    $key = $Matches[1]; $value = $Matches[2].Trim()
    if ($key -eq "models-preset" -and -not (Split-Path -IsAbsolute $value)) { $value = Join-Path $ConfigDir $value }
    if (Test-TakesValue $key) {
        $serverArgs += @("--$key", $value)
    } elseif ($value -match '^(1|true|on|yes)$') {
        $serverArgs += "--$key"
    }
}
if ($LogFile) { $serverArgs += @("--log-file", $LogFile) }
$serverArgs += $ExtraArgs

Write-Output "Starting $($exe.FullName)"
Write-Output "  $($serverArgs -join ' ')"
Write-Output "  models: $env:HF_HUB_CACHE"
& $exe.FullName @serverArgs
exit $LASTEXITCODE
