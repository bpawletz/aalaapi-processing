<#
.SYNOPSIS
    Stops all WebODM / NodeODM / 3DGS Splat containers in the unified -p webodm stack
    and terminates the WSL2 keepalive process while preserving persistent volumes.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$distro = "Debian"
$wslHome = (wsl -d $distro -- bash -c 'printf %s "$HOME"').Trim()
$webodmDir = if ($env:WSL_WEBODM_DIR) { $env:WSL_WEBODM_DIR } else { "$wslHome/WebODM" }
$hasNodeOdx = ((wsl -d $distro -- bash -c "test -f '$webodmDir/docker-compose.nodeodx.gpu.nvidia.yml' && echo yes || echo no").Trim() -eq "yes")
$gpuComposeFile = if ($hasNodeOdx) { "docker-compose.nodeodx.gpu.nvidia.yml" } else { "docker-compose.nodeodm.gpu.nvidia.yml" }
$overrideFileName = if ($hasNodeOdx) { "docker-compose.aalaapi.nodeodx.yml" } else { "docker-compose.aalaapi.yml" }
$winOverride = Join-Path $PSScriptRoot $overrideFileName
$winSplatCompose = Join-Path $PSScriptRoot "docker-compose.splat.yml"
$winSplatDir = Join-Path $PSScriptRoot "splat"
$wslOverride = (wsl -d $distro -- wslpath -a ($winOverride -replace '\\', '/')).Trim()
$wslSplatCompose = (wsl -d $distro -- wslpath -a ($winSplatCompose -replace '\\', '/')).Trim()
$wslSplatDir = (wsl -d $distro -- wslpath -a ($winSplatDir -replace '\\', '/')).Trim()
$keepalivePidFile = Join-Path $env:TEMP "webodm-wsl-keepalive.pid"

Write-Host "Stopping WebODM / NodeODM / 3DGS Splat containers..." -ForegroundColor Cyan
$composeCmd = @"
export WO_PORT=8000
export WO_HOST=localhost
export WO_DB_DIR=dbdata
export WO_MEDIA_DIR=appmedia
export WO_BROKER=redis://broker
export WO_DEFAULT_NODES=1
export SPLAT_CONTEXT_DIR='$wslSplatDir'
if service docker status >/dev/null 2>&1; then
  cd '$webodmDir'
  docker compose -p webodm \
    -f docker-compose.yml \
    -f $gpuComposeFile \
    -f '$wslOverride' \
    -f '$wslSplatCompose' \
    stop
else
  echo "Docker is already stopped."
fi
"@
($composeCmd -replace "`r`n", "`n") | wsl -d $distro -- bash -c "tr -d '\r' | bash -s"

if (Test-Path $keepalivePidFile) {
    $savedPid = (Get-Content $keepalivePidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($savedPid) {
        $proc = Get-Process -Id $savedPid -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $savedPid -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped WSL2 keepalive (PID $savedPid)." -ForegroundColor DarkGray
        }
    }
    Remove-Item $keepalivePidFile -Force -ErrorAction SilentlyContinue
}

Write-Host "Aalaapi Processing stack stopped cleanly." -ForegroundColor Green
