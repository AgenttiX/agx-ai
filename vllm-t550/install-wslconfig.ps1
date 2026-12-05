<#
.SYNOPSIS
Copies .wslconfig of this directory to %UserProfile%\.wslconfig, where WSL 2 (and Docker Desktop) read it.

.DESCRIPTION
An existing, different %UserProfile%\.wslconfig is first backed up as .wslconfig.bak. The new settings take effect
after "wsl --shutdown", which stops all WSL distributions and Docker Desktop; with -Shutdown, the script runs it.

.EXAMPLE
.\install-wslconfig.ps1             # copy, then run "wsl --shutdown" and start Docker Desktop yourself
.\install-wslconfig.ps1 -Shutdown   # copy and shut down WSL 2
#>
param([switch]$Shutdown)

$ErrorActionPreference = "Stop"
$src = Join-Path $PSScriptRoot ".wslconfig"
$dst = Join-Path $env:USERPROFILE ".wslconfig"

if (Test-Path $dst) {
    if ((Get-FileHash $src).Hash -eq (Get-FileHash $dst).Hash) {
        Write-Host "$dst is already up to date."
    } else {
        Copy-Item $dst "$dst.bak" -Force
        Write-Host "Backed up the previous $dst as $dst.bak."
        Copy-Item $src $dst -Force
        Write-Host "Copied $src to $dst."
    }
} else {
    Copy-Item $src $dst
    Write-Host "Copied $src to $dst."
}

if ($Shutdown) {
    wsl --shutdown
    Write-Host "WSL 2 was shut down. Start Docker Desktop again."
} else {
    Write-Host "Run 'wsl --shutdown' (stops Docker Desktop too) for the settings to take effect."
}
