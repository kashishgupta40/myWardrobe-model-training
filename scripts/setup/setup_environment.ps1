# Automated PowerShell Environment Setup Script
Write-Host "====================================================" -ForegroundColor Cyan
Write-Host " Setting up myWardrobe-model-training Environment" -ForegroundColor Cyan
Write-Host "====================================================" -ForegroundColor Cyan

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path "$ScriptDir\..\.."

Set-Location $RepoRoot

if (-not (Test-Path ".venv")) {
    Write-Host "[SETUP] Creating Python Virtual Environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "[SETUP] Virtual environment (.venv) already exists." -ForegroundColor Green
}

Write-Host "[SETUP] Upgrading pip, setuptools, and wheel..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel

Write-Host "[SETUP] Installing requirements-cpu.txt..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -m pip install -r requirements/requirements-cpu.txt

Write-Host "[SETUP] Checking PyTorch and CUDA installation..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe scripts/setup/check_environment.py

Write-Host "====================================================" -ForegroundColor Cyan
Write-Host " Environment Setup Complete!" -ForegroundColor Green
Write-Host "====================================================" -ForegroundColor Cyan
