$ErrorActionPreference = "Stop"

Write-Host "正在启动 ApexTutor 后端 (http://127.0.0.1:8000) 与前端 (http://127.0.0.1:5173)..." -ForegroundColor Cyan

$backendJob = Start-Process -FilePath "$PSScriptRoot\backend\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -WorkingDirectory "$PSScriptRoot\backend" `
    -PassThru

$frontendJob = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev" `
    -WorkingDirectory "$PSScriptRoot\frontend" `
    -PassThru

Write-Host "后端 PID: $($backendJob.Id) | 前端 PID: $($frontendJob.Id)" -ForegroundColor Green
Write-Host "请在浏览器打开 http://127.0.0.1:5173" -ForegroundColor Yellow
Write-Host "按 Ctrl+C（或按 Q 键）即可立即停止前后端所有进程..." -ForegroundColor Yellow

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
