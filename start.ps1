<#
.SYNOPSIS
    Unified launcher for Aalaapi-Sky local GPU processing in WSL2 Debian:
    WebODM (:8000), NodeODM/NodeODX (:3000), and 3DGS Splat Service (:8100 / :3100).

.PARAMETER Profile
    Which services to launch:
      all      - Full WebODM + GPU NodeODM/NodeODX + 3DGS Splat Service
      webodm   - Full WebODM + GPU NodeODM/NodeODX only (default)
      nodeonly - GPU NodeODM/NodeODX (:3000) only
      splat    - 3DGS Splat Service (:8100 / :3100) + shared Valkey broker only (no Postgres/WebODM/NodeODX)

.PARAMETER NodeOnly
    Shorthand alias for -Profile nodeonly.

.PARAMETER Build
    Force rebuilding splat Docker images even if they already exist locally.

.PARAMETER NoBuild
    Skip rebuilding splat Docker images (now the default when images already exist locally).
#>
[CmdletBinding()]
param(
    [ValidateSet("all", "webodm", "nodeonly", "splat")]
    [string]$Profile = "webodm",
    [switch]$NodeOnly,
    [switch]$Build,
    [switch]$NoBuild,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 3000
)

$ErrorActionPreference = "Stop"
if ($NodeOnly) { $Profile = "nodeonly" }

$distro = "Debian"
$wslHome = (wsl -d $distro -- bash -c 'printf %s "$HOME"').Trim()
$webodmDir = if ($env:WSL_WEBODM_DIR) { $env:WSL_WEBODM_DIR } else { "$wslHome/WebODM" }

$hasNodeOdx = ((wsl -d $distro -- bash -c "test -f '$webodmDir/docker-compose.nodeodx.gpu.nvidia.yml' && echo yes || echo no").Trim() -eq "yes")
$gpuComposeFile = if ($hasNodeOdx) { "docker-compose.nodeodx.gpu.nvidia.yml" } else { "docker-compose.nodeodm.gpu.nvidia.yml" }
$nodeServiceName = if ($hasNodeOdx) { "node-odx-1" } else { "node-odm" }
$overrideFileName = if ($hasNodeOdx) { "docker-compose.aalaapi.nodeodx.yml" } else { "docker-compose.aalaapi.yml" }

$winOverride = Join-Path $PSScriptRoot $overrideFileName
$winSplatCompose = Join-Path $PSScriptRoot "docker-compose.splat.yml"
$winSplatDir = Join-Path $PSScriptRoot "splat"

$wslOverride = (wsl -d $distro -- wslpath -a ($winOverride -replace '\\', '/')).Trim()
$wslSplatCompose = (wsl -d $distro -- wslpath -a ($winSplatCompose -replace '\\', '/')).Trim()
$wslSplatDir = (wsl -d $distro -- wslpath -a ($winSplatDir -replace '\\', '/')).Trim()
$keepalivePidFile = Join-Path $env:TEMP "webodm-wsl-keepalive.pid"

Write-Host "[1/4] Ensuring WSL2 ($distro) keepalive is running..." -ForegroundColor Cyan
$keepaliveRunning = $false
if (Test-Path $keepalivePidFile) {
    $savedPid = (Get-Content $keepalivePidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($savedPid -and (Get-Process -Id $savedPid -ErrorAction SilentlyContinue)) {
        $keepaliveRunning = $true
    }
}
if (-not $keepaliveRunning) {
    $startup = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly
    $res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "wsl.exe -d $distro -- sleep infinity"
        ProcessStartupInformation = $startup
    }
    if ($res.ReturnValue -ne 0 -or -not $res.ProcessId) {
        throw "Failed to start detached WSL2 keepalive (ReturnValue=$($res.ReturnValue))."
    }
    Set-Content -Path $keepalivePidFile -Value $res.ProcessId
    Write-Host "      Started detached WSL2 keepalive (PID $($res.ProcessId))" -ForegroundColor DarkGray
} else {
    Write-Host "      WSL2 keepalive already running (PID $savedPid)" -ForegroundColor DarkGray
}

Write-Host "[2/4] Starting Docker daemon in WSL2 ($distro)..." -ForegroundColor Cyan
wsl -d $distro -u root -- bash -c "service docker status >/dev/null 2>&1 || service docker start"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to start Docker daemon in WSL2 ($distro)."
}

$includeSplat = ($Profile -eq "all" -or $Profile -eq "splat")
$splatComposeFlag = if ($includeSplat) { "-f '$wslSplatCompose'" } else { "" }

$needsSplatBuild = $false
if ($includeSplat -and -not $NoBuild) {
    if ($Build) {
        $needsSplatBuild = $true
    } else {
        $missingImgs = ((wsl -d $distro -- sh -c 'for img in webodm-splat-api webodm-splat-web webodm-splat-worker; do docker image inspect "$img" >/dev/null 2>&1 || echo "$img"; done') -join '').Trim()
        if ($missingImgs) { $needsSplatBuild = $true }
    }
}
$buildFlag = if ($needsSplatBuild) { "--build" } else { "--no-build" }

$targetServices = switch ($Profile) {
    "nodeonly" { $nodeServiceName }
    "splat"    { "broker splat-api splat-web splat-worker" }
    default    { "" }
}

Write-Host "[3/4] Launching Aalaapi Processing stack (Profile: $Profile)..." -ForegroundColor Cyan
$composeCmd = @"
export WO_PORT=8000
export WO_HOST=localhost
export WO_DB_DIR=dbdata
export WO_MEDIA_DIR=appmedia
export WO_BROKER=redis://broker
export WO_DEFAULT_NODES=1
export WO_DEBUG=NO
export WO_DEV=NO
export NODEODM_BIND_HOST='$BindHost'
export NODEODM_PORT='$Port'
export SPLAT_CONTEXT_DIR='$wslSplatDir'
cd '$webodmDir'
docker compose -p webodm \
  -f docker-compose.yml \
  -f $gpuComposeFile \
  -f '$wslOverride' \
  $splatComposeFlag \
  up -d $buildFlag $targetServices
"@

($composeCmd -replace "`r`n", "`n") | wsl -d $distro -- bash -c "tr -d '\r' | bash -s"
if ($LASTEXITCODE -ne 0) {
    throw "docker compose up failed."
}

Write-Host "[4/4] Verifying active service endpoints..." -ForegroundColor Cyan

if ($Profile -eq "all" -or $Profile -eq "webodm" -or $Profile -eq "nodeonly") {
    $ready = $false
    $info = $null
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $info = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/info" -TimeoutSec 3
            $ready = $true
            break
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if ($ready) {
        Write-Host "  [+] NodeODM API   : http://127.0.0.1:$Port (v$($info.version) · $($info.engine))" -ForegroundColor Green
    } else {
        Write-Warning "NodeODM did not respond on http://127.0.0.1:$Port/info within 30s."
    }
    if ($Profile -ne "nodeonly") {
        Write-Host "  [+] WebODM Web UI : http://localhost:8000" -ForegroundColor Green
    }
}

if ($includeSplat) {
    $splatReady = $false
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:8100/health" -TimeoutSec 3
            if ($h.status -eq "ok") { $splatReady = $true; break }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if ($splatReady) {
        Write-Host "  [+] Splat API     : http://127.0.0.1:8100/docs (Valkey DB/1 + Local Volume)" -ForegroundColor Green
        Write-Host "  [+] Splat Viewer  : http://127.0.0.1:3100" -ForegroundColor Green
    } else {
        Write-Warning "Splat API did not respond on http://127.0.0.1:8100/health within 30s."
    }
}
