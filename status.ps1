<#
.SYNOPSIS
    Checks WSL2 Docker containers, GPU passthrough, NodeODM (:3000), WebODM (:8000),
    Splat API (:8100), and Splat Viewer (:3100).
#>
[CmdletBinding()]
param(
    [int]$Port = 3000
)

$distro = "Debian"

Write-Host "=== Docker Containers (WSL2 $distro) ===" -ForegroundColor Cyan
wsl -d $distro -- bash -c "if service docker status >/dev/null 2>&1; then docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'; else echo 'Docker is NOT running.'; fi"

Write-Host ""
Write-Host "=== GPU Status (NodeODX / Splat Worker) ===" -ForegroundColor Cyan
$gpuCheckCmd = @'
GPU_CTR=$(docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^(node-odx-1|webodm-node-odm-1|webodm-splat-worker-1)$' | head -n 1)
if [ -n "$GPU_CTR" ]; then
  docker exec "$GPU_CTR" nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
else
  echo 'No GPU processing container is currently running.'
fi
'@ -replace "`r`n", "`n"
$gpuCheckCmd | wsl -d $distro -- bash -c "tr -d '\r' | bash -s"

Write-Host ""
Write-Host "=== NodeODM API (http://127.0.0.1:$Port/info) ===" -ForegroundColor Cyan
try {
    $info = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/info" -TimeoutSec 3
    Write-Host "ONLINE - NodeODM v$($info.version) | Engine: $($info.engine) $($info.engineVersion) | Queue: $($info.taskQueueCount)" -ForegroundColor Green
} catch {
    Write-Host "OFFLINE" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== WebODM Web UI (http://localhost:8000) ===" -ForegroundColor Cyan
try {
    $resp = Invoke-WebRequest -Uri "http://localhost:8000" -UseBasicParsing -TimeoutSec 3
    Write-Host "ONLINE - HTTP $($resp.StatusCode)" -ForegroundColor Green
} catch {
    Write-Host "OFFLINE" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== 3DGS Splat API (http://127.0.0.1:8100/health) ===" -ForegroundColor Cyan
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:8100/health" -TimeoutSec 3
    Write-Host "ONLINE - status=$($h.status)" -ForegroundColor Green
} catch {
    Write-Host "OFFLINE" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== 3DGS Splat Viewer (http://127.0.0.1:3100) ===" -ForegroundColor Cyan
try {
    $v = Invoke-WebRequest -Uri "http://127.0.0.1:3100" -UseBasicParsing -TimeoutSec 3
    Write-Host "ONLINE - HTTP $($v.StatusCode)" -ForegroundColor Green
} catch {
    Write-Host "OFFLINE" -ForegroundColor Yellow
}
