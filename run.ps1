$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Error "未找到 .venv 虚拟环境，请先安装依赖。"
    exit 1
}

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  GuitarTab Studio — AI 自动吉他扒谱工作室" -ForegroundColor Yellow
Write-Host "  访问地址: http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "  按 Ctrl+C 停止服务" -ForegroundColor DarkGray
Write-Host "==================================================" -ForegroundColor Cyan

Start-Job -ScriptBlock {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:8000"
} | Out-Null

& $venvPython -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
