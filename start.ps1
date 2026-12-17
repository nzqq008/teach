$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$root = $PSScriptRoot
$backendPy = Join-Path $root "backend\.venv\Scripts\python.exe"
$frontendDir = Join-Path $root "frontend"
$envFile = Join-Path $root ".env"
$envExample = Join-Path $root ".env.example"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "   ApexTutor 微积分诊断教学 Agent 启动器" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# 1. Environment checks
if (-not (Test-Path $envFile) -and (Test-Path $envExample)) {
    Copy-Item $envExample $envFile
    Write-Host "[提示] 未检测到 .env，已自动从 .env.example 生成。" -ForegroundColor Yellow
}

if (-not (Test-Path $backendPy)) {
    Write-Host "[错误] 未找到后端虚拟环境: $backendPy" -ForegroundColor Red
    Write-Host "请先在 backend 目录创建 .venv 并安装依赖。" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path (Join-Path $frontendDir "node_modules"))) {
    Write-Host "[提示] 未检测到 frontend/node_modules，正在自动安装前端依赖..." -ForegroundColor Yellow
    Push-Location $frontendDir
    & npm.cmd install
    Pop-Location
}

# 2. Launch backend & frontend
Write-Host "[1/2] 正在启动后端服务 (http://127.0.0.1:8000)..." -ForegroundColor Green
$backendJob = Start-Process -FilePath $backendPy `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -WorkingDirectory (Join-Path $root "backend") `
    -PassThru

Write-Host "[2/2] 正在启动前端界面 (http://127.0.0.1:5173)..." -ForegroundColor Green
$frontendJob = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev" `
    -WorkingDirectory $frontendDir `
    -PassThru

Write-Host "后端 PID: $($backendJob.Id) | 前端 PID: $($frontendJob.Id)" -ForegroundColor DarkGray

# 3. Wait for frontend to be ready and auto-open browser
$url = "http://127.0.0.1:5173"
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    if ($backendJob.HasExited -or $frontendJob.HasExited) { break }
    try {
        $resp = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 1 -ErrorAction Stop
        if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500) {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if ($ready) {
    Write-Host "`n服务已就绪！正在自动打开浏览器: $url" -ForegroundColor Cyan
    Start-Process $url
} else {
    Write-Host "`n请手动在浏览器打开: $url" -ForegroundColor Yellow
}

Write-Host "按 Q 键或 Ctrl+C 即可一键停止前后端所有进程..." -ForegroundColor Yellow

try {
    while (-not $backendJob.HasExited -and -not $frontendJob.HasExited) {
        if ([Console]::KeyAvailable) {
            $key = [Console]::ReadKey($true)
            if ($key.Key -eq 'Q') { break }
        }
        Start-Sleep -Milliseconds 250
    }
} finally {
    Write-Host "`n正在清理前后端进程树..." -ForegroundColor Yellow
    if (-not $backendJob.HasExited) {
        & taskkill /PID $backendJob.Id /T /F 2>$null | Out-Null
    }
    if (-not $frontendJob.HasExited) {
        & taskkill /PID $frontendJob.Id /T /F 2>$null | Out-Null
    }
    Write-Host "已全部停止。" -ForegroundColor Green
}
